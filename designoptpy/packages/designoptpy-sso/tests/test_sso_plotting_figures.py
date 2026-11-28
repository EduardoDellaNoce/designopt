# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test box, interval, region, metric, and component-evolution figures.

Plot functions draw on supplied axes or create figures that the caller owns. They save figures
only below a requested folder. A failure closes the figures that the call created and keeps the
caller's figures.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import Collection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
        """Return performance deficits and no physical requirements.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) containing sum(samples**2) - 1 and physical
            shape (n, 0).

        Notes
        -----
        The performance deficit sum(samples**2) - 1 accepts coordinates whose squared-distance
        sum is at most one. An empty physical matrix imposes no physical requirement.
        """

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


def test_custom_linewidth_reaches_one_dimensional_box_artist() -> None:
    """User line style overrides replace the one-dimensional defaults.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    User style options take precedence on the returned public interval artist.

    Regression: Prevent one-dimensional box defaults from overriding a supplied line width.
    """
    _, axis = plt.subplots()
    artists = plot_box(axis, Box([0], [1]), linewidth=3)
    assert artists[0].get_linewidth() == pytest.approx(3)


def test_one_dimensional_box_preserves_endpoints_and_supplied_height() -> None:
    """The visible interval runs from two to five at the supplied height three.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Public path coordinates must represent [2, 5] at the requested height 3.

    Regression: Prevent interval rendering from changing endpoints, height, or target axes.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Patch transforms map unit paths to physical data coordinates before comparing geometry.

    Regression: Prevent rectangle rendering from changing corners, axes, or transparent fill.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Perspective projection changes displayed coordinates. The test applies the public axes
    projection to the eight literal corners. It then compares public rendered paths with a
    tolerance.

    Regression: Three-dimensional box rendering dropping projected corners or clipping its bounds.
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
    """Intervals show design ranges, corridor lines, values, and variable labels.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both variable intervals span fractions 0.2 to 0.8 of their respective design domains.

    Regression: Preserve normalized interval coordinates, corridor style, and variable labels.
    """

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
    """Intervals outside the supplied design space cannot be normalized as valid geometry.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A normalized design interval must remain inside its declared design-space bounds.

    Regression: Reject intervals that extend beyond the supplied normalization domain.
    """
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="inside"):
        plot_intervals(
            axes,
            np.array([[0.0, 0.0], [2.0, 2.0]]),
            design_space_lower_bound=0.5,
            design_space_upper_bound=3.0,
        )


def test_interval_plot_rejects_an_invalid_box_instead_of_drawing_nothing() -> None:
    """A box array whose lower bound 1 exceeds its upper bound 0 raises ValueError.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Lower bounds above upper bounds describe invalid geometry and must fail before drawing.

    Regression: Prevent reversed interval bounds from silently producing empty graphics.
    """
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="ordered"):
        plot_intervals(axes, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert not axes.lines


def test_interval_plot_rejects_labels_that_do_not_cover_every_variable() -> None:
    """A two-variable interval plot requires one supplied label for each variable.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One label per displayed variable keeps the coordinate-to-name mapping unambiguous.

    Regression: Reject incomplete variable-label lists for interval plots.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``plot_region`` and a direct two-dimensional slice accept the same ``dimensions`` order.

    Regression: Prevent plot helpers from sorting or ignoring the requested coordinate orientation.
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


def _projected_vertices(axes: Axes, artist: Poly3DCollection) -> FloatArray:
    """Draw the figure and return the displayed two-dimensional vertices of a 3-D collection.

    Parameters
    ----------
    axes : Axes
        Supplied target axes that define the public rendering coordinate transform.
    artist : Poly3DCollection
        Three-dimensional surface collection whose projected paths will be read after drawing.

    Returns
    -------
    ndarray of float
        Displayed vertex coordinates of shape (n_vertices, 2), concatenated from the
        collection's public projected paths.

    Notes
    -----
    Matplotlib computes spatial collection paths during drawing. The helper therefore reads
    public paths only after the canvas has updated.
    """
    axes.figure.canvas.draw()
    return np.concatenate([path.vertices for path in artist.get_paths()])


def _projected_points(axes: Axes3D, points: FloatArray) -> FloatArray:
    """Return the displayed two-dimensional position of each point of three-dimensional axes.

    Parameters
    ----------
    axes : Axes3D
        Supplied target axes that define the public rendering coordinate transform.
    points : ndarray of float
        Controlled design rows in global coordinate order.

    Returns
    -------
    ndarray of float
        Displayed coordinates of shape (n, 2), aligned with the input three-dimensional point
        rows.

    Notes
    -----
    Perspective projection maps each three-coordinate row to two displayed coordinates using the
    current camera transform.
    """
    projection = cast(Axes3D, axes).get_proj()
    x, y, _ = proj3d.proj_transform(*np.asarray(points, dtype=float).T, projection)
    return np.column_stack((x, y))


def test_candidate_plots_support_step_size_and_fixed_variables() -> None:
    """Render slices of the region x - z >= 0.1 in the unit cube over its plot envelope.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cut bounds the envelope ``sampling_box`` to x in [0.1, 1] and z in [0, 0.9]. At z = 0.5
    the region is x >= 0.6; the slices locate that boundary within one grid step. The 3-D
    surface stays in the envelope and contains the face x = 1. It also reaches within one grid
    step of the region edge x = 0.1, z = 0.

    Regression: Keep sliced cut boundaries, envelope bounds, and closed spatial surfaces.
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
    dimension: int,
    plotter: Callable[..., tuple[Line2D, ...] | QuadContourSet | Poly3DCollection],
    projection: str | None,
) -> None:
    """Draw on the supplied axes even when membership selects another figure.

    Parameters
    ----------
    dimension : int
        Positive integer number of design coordinates.
    plotter : callable
        Public plotting function selected for this case's geometry or metric family.
    projection : str | None
        Matplotlib axes projection: '3d' for a spatial plot, otherwise None.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Explicit axes references preserve the target after callback side effects. The borrowed axes
    retain their data and display limits.

    Regression: Prevent membership callback axes changes from redirecting candidate graphics.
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

        def classify(self, samples: FloatArray) -> SimpleNamespace:
            """Return spherical membership and score after changing the current axes.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            SimpleNamespace
                One inside label and one guidance score per queried row, exposed as is_inside
                and score.

            Notes
            -----
            Explicit target axes must remain authoritative while the borrowed axes keep their
            data and limits.
            """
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
    """Render the full interval, square, or cube when every label is inside and every score NaN.

    Parameters
    ----------
    plot_dimension : int
        Number of displayed design coordinates.
    plotter : callable
        Public slice plotter for the displayed dimension.
    projection : str | None
        Use three-dimensional axes for the cube and ordinary axes otherwise.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The labels are authoritative. A NaN score gives no boundary location, so the node gets a
    tiny score of its label's sign, and the drawn region equals the membership at every node.

    Regression: Prevent unavailable scores from shrinking an entirely inside region.
    """
    classified_batches = []

    class Region:
        """Classify finite unit-domain rows and retain the actual requests."""

        bounds = Box(np.zeros(plot_dimension), np.ones(plot_dimension))
        plot_envelope = bounds

        def classify(self, samples: FloatArray) -> SimpleNamespace:
            """Check the requested rows and return inside labels with NaN scores.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            SimpleNamespace
                One inside label and one guidance score per queried row, exposed as is_inside
                and score.

            Notes
            -----
            Boolean membership is authoritative; NaN scores cannot supply a contradictory
            boundary location.
            """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The score is affine between neighboring grid nodes on each side. The linear zero crossing
    between the outside node and the inside node is therefore the exact interval end.

    Regression: One-dimensional boundaries snapping to grid nodes instead of score zero crossings.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The plane x = 0.2 lies between the grid nodes 0 and 0.25. Two camera views separate the
    three coordinates of the projected vertices.

    Regression: Prevent three-dimensional affine boundaries from snapping to the sampling grid.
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
    """An always-inside analytical region with evidence in [0.2, 0.8] is drawn over [0, 1].

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Analytical membership remains defined over its domain unless explicit sampling bounds
    restrict it.

    Regression: Retained evidence shrinking an analytical region's declared plot envelope.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The relaxed evidence box is [0.2, 0.9] x [0.2, 0.4]. The grid covers it instead of the unit
    domain, so the same step resolves the region more finely. At step 0.25 the nodes are 0.2,
    0.375, 0.55, 0.725, and 0.9. The box score is affine between 0.375 and 0.55, so the
    interpolated upper end is exactly 0.4; the lower end is the envelope end 0.2.

    Regression: Preserve the relaxed evidence envelope and its interpolated box boundary.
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
    """Step 0.3 gives ceil(1 / 0.3) = 4 equal segments: nodes 0, 0.25, 0.5, 0.75, and 1.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Ceil(1 / 0.3) gives four equal segments, so the nodes are spaced by 0.25.

    Regression: Fractional step requests producing unequal segments or omitting endpoints.
    """
    queried: list[np.ndarray] = []

    class Region:
        """Record the queried rows and accept every row."""

        bounds = Box([0.0], [1.0])
        plot_envelope = bounds

        def classify(self, samples: FloatArray) -> SimpleNamespace:
            """Record the rows and return inside labels with the score -1.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            SimpleNamespace
                One inside label and one guidance score per queried row, exposed as is_inside
                and score.

            Notes
            -----
            Ceil(1 / 0.3) gives four equal segments, so the nodes are spaced by 0.25.
            """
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
        """Set the unit domain of ``dimension`` coordinates and an empty query record.

        Parameters
        ----------
        dimension : int
            Positive integer number of design coordinates.

        Returns
        -------
        None
            No return value.
        """
        self.bounds = Box(np.zeros(dimension), np.ones(dimension))
        self.plot_envelope = self.bounds
        self.query_rows: list[int] = []

    def classify(self, samples: FloatArray) -> SimpleNamespace:
        """Record the row count and return inside labels with the score -1.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        SimpleNamespace
            One inside label and one guidance score per queried row, exposed as is_inside and
            score.

        Notes
        -----
        Every supplied row is inside with score -1; query row counts expose batching and
        preflight behavior.
        """
        self.query_rows.append(len(samples))
        return SimpleNamespace(
            is_inside=np.ones(len(samples), dtype=bool), score=-np.ones(len(samples))
        )


@pytest.mark.parametrize("step_size", [0.0, -0.1, np.nan, 2.0])
def test_candidate_plot_step_size_must_lie_in_the_unit_interval(step_size: float) -> None:
    """A step outside (0, 1] raises before any query; a step of 2 is not one segment.

    Parameters
    ----------
    step_size : float
        Deliberately invalid relative grid step: zero, negative, NaN, or greater than one.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A relative step must lie in (0, 1]; values above one do not mean one segment.

    Regression: Reject invalid grid steps before invoking membership.
    """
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
    """Step 0.5 queries 3 nodes per displayed coordinate: 3, 9, or 27 nodes in total.

    Parameters
    ----------
    dimension : int
        Positive integer number of design coordinates.
    plotter : callable
        Public plotting function selected for this case's geometry or metric family.
    projection : str | None
        Matplotlib axes projection: '3d' for a spatial plot, otherwise None.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A cap equal to that count draws the plot. One node less raises before any query.

    Regression: Prevent grid admission from counting cells instead of queried nodes.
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
    """Step 0.25 gives 5 nodes; batches of 2 query 2, 2, and 1 rows, and None one query.

    Parameters
    ----------
    batch_size : int | None
        Membership query row cap, or None for one full-grid batch.
    rows : list[int]
        Expected number of rows in each membership query.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Five grid nodes split into [2, 2, 1] rows under a two-row cap and one batch without a cap.

    Regression: Preserve query batching without changing the rendered interval.
    """
    region = _RecordingInsideRegion(1)
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(
        axes, cast(CandidateRegion, region), step_size=0.25, membership_batch_size=batch_size
    )
    assert region.query_rows == rows
    np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0], atol=1e-12)


def _assert_saved_figures(folder: Path, formats: tuple[str, ...] = ("png",)) -> None:
    """Decode saved raster images and parse vector images from the controlled output folder.

    Parameters
    ----------
    folder : Path
        Existing temporary directory that contains the exported image files.
    formats : tuple[str, ...]
        Requested image suffixes; this helper decodes PNG and parses SVG files. Default:
        ('png',).

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The selected formats must appear. File names, layout, and total figure counts can change.
    PNG means Portable Network Graphics. SVG means Scalable Vector Graphics.

    Raster data must be finite and nonconstant; SVG needs a valid root with dimensions. Names
    and total file counts are not prescribed.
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


def _base_fields() -> dict[
    str, tuple[OptimizationPhase, ...] | FloatArray | IntArray | float | None
]:
    """Build the constructor arguments shared by every box metric record.

    No inputs.

    Returns
    -------
    dict
        The constructor arguments shared by every box metric record.

    Notes
    -----
    The two literal iterations keep distinct before/after measures, making swapped stages or
    missing histories visible.
    """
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
    """Build a two-iteration box metric record with only the core series.

    No inputs.

    Returns
    -------
    BoxRunMetrics
        A two-iteration box metric record with only the core series.

    Notes
    -----
    Only common metric fields are supplied; omitted optional histories remain unavailable rather
    than inferred.
    """
    return BoxRunMetrics(**_base_fields())  # type: ignore[arg-type]


def _full_box_metrics() -> BoxRunMetrics:
    """Build a box metric record with interval, label, measure, and timing series.

    No inputs.

    Returns
    -------
    BoxRunMetrics
        A box metric record with interval, label, measure, and timing series.

    Notes
    -----
    The literal normalized spans, counts, and stage times are independent expected plot
    coordinates, not optimizer estimates.
    """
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
    """Build a two-iteration component metric record with only the core series.

    No inputs.

    Returns
    -------
    ComponentRunMetrics
        A two-iteration component metric record with only the core series.

    Notes
    -----
    Component measures and padding ratios extend the shared two-iteration histories with
    independent component-specific series.
    """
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
    """Build a component metric record with component, padding, label, and timing series.

    No inputs.

    Returns
    -------
    ComponentRunMetrics
        A component metric record with component, padding, label, and timing series.

    Notes
    -----
    Optional normalized component measures, counts, and stage times provide literal expected
    plot series.
    """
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
    """Require a literal metric series among the publicly exposed plotted lines or bars.

    Parameters
    ----------
    figures : tuple[Figure, ...]
        Figures whose public line and bar data will be inspected.
    expected : list[float]
        Expected one-dimensional vertical metric series to find among the plotted lines, or
        among the bar heights of one bar series (a stacked bar series has its own heights).
    linewidth : float | None
        Expected line width for matching lines, or None to check values only. Default: None.
        A width check requires the series to be drawn as a line.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Shape equality precedes numerical comparison. The absolute tolerance is 1e-12; the plot's
    number and arrangement of views may change.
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
    """Every view backed by the core box metric fields becomes its own figure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each populated core view must draw data (lines, bars, or point collections), and the core
    series must appear with their original values.

    Regression: Prevent core box measure and purity histories from disappearing from metric figures.
    """
    figures = plot_box_metrics(_box_metrics())
    assert figures
    _assert_series(figures, [1.2, 1.7])
    _assert_series(figures, [1.0, 1.6])
    _assert_series(figures, [0.5, 0.8])
    for figure in figures:
        assert isinstance(figure, Figure)
        assert any(axis.lines or axis.containers or axis.collections for axis in figure.axes)


def test_sample_count_view_derives_no_missing_good_sample_series() -> None:
    """Metrics without the acceptable-and-useful counts draw no such count line.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Purity 0.5 and 0.8 of 10 samples would give 5 and 8 acceptable samples. That is not the
    acceptable-and-useful count, so the view must not derive it from the purity.

    Regression: Prevent purity from being used to fabricate acceptable-and-useful sample counts.
    """
    figures = plot_box_metrics(_box_metrics())
    labels = {
        text.get_text() for figure in figures for legend in figure.legends for text in legend.texts
    }
    assert "samples evaluated" in labels
    assert "good samples" not in labels
    assert "acceptable and useful samples" not in labels


def test_optional_box_metric_series_are_rendered(tmp_path: Path) -> None:
    """Populated optional interval, count, and timing fields appear in plotted data.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Optional retained fields define their own views only when the metric record contains them.

    Regression: Preserve optional interval, count, and timing series in plots and saved images.
    """
    figures = plot_box_metrics(_full_box_metrics(), save_folder=tmp_path)
    _assert_saved_figures(tmp_path)
    assert figures
    _assert_series(figures, [0.4, 0.6])
    _assert_series(figures, [6.0, 9.0])
    _assert_series(figures, [0.01, 0.02])


def test_single_column_metric_views_are_one_column_wide() -> None:
    """``column="single"`` sizes every metric view for one column of a paper.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One column is about 3.4 inches wide, so each figure is that wide and its tick labels
    are 9 points (12 points at full width). An unknown layout name raises ``ValueError``.

    Regression: Prevent the one-column layout from falling back to the full-width size,
    which shrinks the text to about 5 points when a full-width figure is printed in one
    column.
    """
    figures = plot_box_metrics(_box_metrics(), column="single")
    try:
        assert figures
        for figure in figures:
            assert figure.get_figwidth() == pytest.approx(3.4, abs=1e-9)
            labels = figure.axes[0].get_yticklabels()
            assert labels[0].get_fontsize() == pytest.approx(9.0, abs=1e-9)
    finally:
        for figure in figures:
            plt.close(figure)
    with pytest.raises(ValueError, match="column"):
        plot_box_metrics(_box_metrics(), column="double")  # type: ignore[arg-type]


def test_growth_view_draws_the_target_purity_of_the_run() -> None:
    """The purity panel draws the run's own target, and a different caller value is refused.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run adapts its growth rate toward ``target_accepted_fraction=0.65``. Without a caller
    value the view draws 0.65; a caller value of 0.8 contradicts the run and raises
    ``ValueError`` before any figure is drawn.

    Regression: Prevent a hand-passed target that the adaptation never used from making the
    growth rule look broken (a drawn 0.8 against a run that used 0.7).
    """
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
    with pytest.raises(ValueError, match="differs from the target of the run"):
        plot_box_metrics(result, target_accepted_fraction=0.8)


def test_box_bounds_view_draws_saved_boxes_as_design_space_positions() -> None:
    """A run that keeps its boxes draws each bound as a position in the design space.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The design space ``[-2, 2] ** 2`` maps a bound ``b`` to ``(b + 2) / 4``, so 0 is the lower
    and 1 the upper design-space bound. The expected series come from the saved boxes of the
    run, not from the drawing code.

    Regression: Prevent the ``IntervalBounds`` view from disappearing, or from drawing raw
    bounds instead of normalized positions, when a box result keeps its candidate boxes.
    """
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
    """The ``formats`` option writes readable raster and vector images.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Decoding PNG and parsing SVG checks that the saved files contain usable image data.

    Regression: Prevent requested raster or vector exports from being omitted or unreadable.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    plotter : callable
        Public plotting function selected for this case's geometry or metric family.
    metrics : callable
        Factory for the selected optimizer family's controlled metric record.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Closing follows rendering. The decoded images and borrowed figure therefore remain valid
    after the owned figures close.

    Regression: Prevent save cleanup from leaking owned figures or closing caller figures.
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
    """The formatter applies its supplied style to each returned figure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every returned view must pass through the formatting hook before handoff.

    Regression: Prevent metric views from bypassing the supplied figure formatter.
    """

    def formatter(figure: Figure) -> None:
        """Apply an observable style to each figure at the hook boundary.

        Parameters
        ----------
        figure : Figure
            Figure supplied to the formatting hook; the plot invocation owns it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Every returned view must pass through the formatting hook before handoff.
        """
        figure.set_facecolor("#13579b")

    figures = plot_box_metrics(_box_metrics(), figure_formatter=formatter)
    assert figures
    for figure in figures:
        np.testing.assert_allclose(
            figure.get_facecolor(), [19 / 255, 87 / 255, 155 / 255, 1], atol=1e-12
        )


def test_line_options_reach_the_plotted_series() -> None:
    """``line_options`` still styles every plotted metric series.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Supplied style applies to each core metric series, not only to a figure shell.

    Regression: Prevent line-style options from being lost in individual metric views.
    """
    figures = plot_box_metrics(_box_metrics(), line_options={"linewidth": 3.0})
    _assert_series(figures, [1.2, 1.7], linewidth=3.0)
    _assert_series(figures, [1.0, 1.6], linewidth=3.0)
    _assert_series(figures, [0.5, 0.8], linewidth=3.0)


def test_total_measure_view_plots_before_and_after_trimming() -> None:
    """The measure plot shows before-trim and after-trim values with the phase boundary.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Iteration indices align the before/after histories. The consolidation phase is shaded
    from the midpoint after the last exploration iteration (1.5) to the end of the axis.

    Regression: Preserve both trim-stage measures and the exploration/consolidation boundary.
    """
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
    """Unavailable, constant, or zero histories draw their views instead of failing.

    Parameters
    ----------
    changes : dict of str to FloatArray or None
        Metric fields that replace those of the full two-iteration record: an unavailable
        last measure, a measure that never changes, a run time of zero, a stage that ran in
        no iteration (NaN in every row), infinite (unavailable) measure and time values, or a
        cumulative run time without stage times whose first value is infinite.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every view still draws data. A NaN stage time means that the stage did not run in that
    iteration. A stage that ran in no iteration is left out, and the other stages stack, so no
    view writes a measured-looking zero time for it. A stage series that was not recorded
    (``None``) keeps the line fallback. Floating-point errors raise inside the call, so an
    infinite value must not reach any arithmetic.

    Regression: Prevent a NaN final measure, an all-zero run time, an unchanged measure, or an
    infinite history from raising, and prevent a stage that never ran from being drawn as a
    measured zero.
    """
    with np.errstate(all="raise"):
        figures = plot_box_metrics(replace(_full_box_metrics(), **changes))  # type: ignore[arg-type]
    assert figures
    for figure in figures:
        assert any(axis.lines or axis.containers or axis.collections for axis in figure.axes)
    grow_times = changes.get("time_elapsed_grow")
    if grow_times is not None and np.all(np.isnan(grow_times)):
        labels = {
            text.get_text() for figure in figures for axis in figure.axes for text in axis.texts
        }
        assert not any(label.startswith("0.00 ") for label in labels)


def test_timing_view_stacks_stages_that_ran() -> None:
    """A stage that did not run in one iteration still stacks with the other stages.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The record has one exploration and one consolidation iteration. Consolidation does not
    grow, so its grow time is NaN. That NaN means that the stage did not run, so it stacks as
    zero seconds: the grow bars are 0.01 and 0.0, and the trim bars 0.03 and 0.04. Both stages
    together stay below the iteration time of 0.1 s.

    Regression: a stage that did not run in every iteration removes the stacked stage bars
    of every box run.
    """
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
    """Box timing views draw the recorded trimming-order and leanness times as stages.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each of the two iterations takes 0.1 s: grow 0.03 s, trimming order 0.02 s, trim 0.03 s,
    and leanness 0.02 s. The stages therefore account for the whole iteration time. Both
    stages must appear by name, and no time may read "not attributed to a stage". Without
    the two stages, 0.04 s of each iteration (40 % of the run) would read as unattributed.

    Regression: box runs record trimming-order and leanness times, but the box timing views
    left them out and reported that time as not attributed to a stage.
    """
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


def test_full_width_timing_view_with_nine_stage_entries_keeps_its_y_label_and_plot_height() -> None:
    """A full-width cumulative timing view with a long legend keeps its axes high enough.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each of the two iterations takes 0.1 s. Six stages take 2 % or more of the run, three
    stages take 1 % each and merge into one minor-stages entry, and 25 % of the time is not
    attributed to a stage. With the consolidation phase, the legend of
    ``CumulativeTimeElapsed`` holds the total run time and nine stage entries. The legend
    and the caption must leave the axes at least the plot height of 1.92 inches, and the
    vertical axis label must lie inside the figure canvas, which a saved image shows whole.

    Regression: a full-width timing view whose tall legend leaves the axes lower than its
    vertical axis label, so the saved image cuts the label.
    """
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
    metrics = replace(
        _full_box_metrics(),
        time_elapsed_iteration=np.array([0.1, 0.1]),
        **{f"time_elapsed_{stage}": np.array([time, time]) for stage, time in stage_times.items()},
    )
    (figure,) = [
        figure
        for figure in plot_box_metrics(metrics)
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
    plot_height = figure.axes[0].get_position().height * figure.get_figheight()
    assert plot_height >= 1.92 - 0.01


def test_full_width_item_views_of_many_items_draw_inside_the_canvas() -> None:
    """Full-width item views of a large problem keep every label inside the figure canvas.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A box run of 36 variables and a component run of 12 components, whose line ends lie
    close together, are the worst case for the direct labels at the line ends. The 36
    labels need more height than the axes has, so they are left out and the legend names the
    variables. The vertical axis label of the component measures is longer than its axes, so
    the figure grows until the label fits. In each view, the drawn content must lie inside
    the canvas, which a saved image shows whole.

    Regression: direct labels stacked above the canvas, and vertical axis labels cut at the
    canvas edge, in the full-width views of a 36-variable truss study.
    """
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


def test_sample_stack_counts_good_samples_not_acceptable_and_useful_ones() -> None:
    """The good and bad stack uses the recorded good counts.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Good means good performance, also for a physically infeasible design. With 8 and 9 good
    samples of 10, of which only 5 and 6 are also acceptable and useful, the stack must show
    8 and 9 good samples and 2 and 1 bad samples.

    Regression: Prevent good but physically infeasible samples from being drawn as bad.
    """
    metrics = replace(
        _box_metrics(),
        number_good_designs=np.array([8, 9]),
        number_acceptable_and_useful_designs=np.array([5, 6]),
    )
    figures = plot_box_metrics(metrics)
    _assert_series(figures, [8.0, 9.0])
    _assert_series(figures, [2.0, 1.0])


def test_end_label_points_at_the_last_recorded_width() -> None:
    """A width history that ends early is labeled at its last recorded iteration.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The second width of each variable is unrecorded (NaN), so the label of each line must
    point with a leader at iteration 1, where its recorded values end, not at the right axis
    edge.

    Regression: Prevent end labels from pointing at values that were never recorded.
    """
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
    """A run without iterations has no history, so it creates no figure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Regression: Prevent empty figures and an identical-axis-limits warning for a run that
    stopped before its first iteration.
    """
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
    """The measure view names both values when the returned measure is not the last one.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A final leanness step can change the returned geometry after the last iteration. The
    last post-trim measure is 1.6; the returned measure 1.2 must appear as its own value.

    Regression: Prevent the view from reporting the last iteration as the returned result.
    """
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


def test_four_digit_values_are_written_without_e_notation() -> None:
    """Values that round to four digits below 10 000 read as whole numbers in the views.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The returned measure 1234.5 rounds to three significant digits as 1230. The cumulative
    run time ends at 74 070 s, which is 1234.5 min in the minute unit of the view (the unit
    of a run of 120 s or more), so its label also reads 1230. The ``g`` format would write
    both as ``1.23e+03``.

    Regression: e notation such as ``1.23e+03`` for a four-digit measure or run time
    (decision P20.1).
    """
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


def test_component_metric_series_are_rendered() -> None:
    """Every view backed by the core component metric fields becomes its own figure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Component-specific series complement the common optimizer metrics and retain their numeric
    values.

    Regression: Prevent component measure or padding-ratio histories from disappearing.
    """
    figures = plot_component_metrics(_component_metrics())
    assert figures
    _assert_series(figures, [0.6, 0.8])
    _assert_series(figures, [0.2, 2 / 7])
    for figure in figures:
        assert any(axis.lines or axis.containers or axis.collections for axis in figure.axes)


def test_optional_component_metric_series_are_rendered(tmp_path: Path) -> None:
    """Populated optional component, count, and timing fields appear in plotted data.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Retained optional fields provide independent evidence beyond the core component histories.

    Regression: Preserve optional normalized component, count, and timing views in saved plots.
    """
    figures = plot_component_metrics(_full_component_metrics(), save_folder=tmp_path)
    _assert_saved_figures(tmp_path)
    assert figures
    _assert_series(figures, [0.3, 0.4])
    _assert_series(figures, [6.0, 9.0])
    _assert_series(figures, [0.02, 0.03])


def _two_iteration_metrics(
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> BoxRunMetrics:
    """Build two iterations with analytically specified metric histories.

    Parameters
    ----------
    record : type[BoxRunMetrics] | type[ComponentRunMetrics]
        Box or component metric record class used to construct the controlled history.

    Returns
    -------
    BoxRunMetrics
        Two iterations with analytically specified metric histories.

    Notes
    -----
    The first iteration explores and the second consolidates. Distinct series make rendering and
    cleanup paths observable.
    """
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
    """Rendering, formatting and saving failures release all invocation-owned figures.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    plotter : callable
        Public plotting function selected for this case's geometry or metric family.
    record : type[BoxRunMetrics] | type[ComponentRunMetrics]
        Box or component metric record class used to construct the controlled history.
    stage : str
        Operation stage where the controlled failure is injected.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Cleanup owns the complete figure suite even when failure occurs after earlier views succeed.

    Regression: Release owned figures after any metric-plot failure and keep caller figures.
    """
    sentinel, axis = plt.subplots()
    before = set(plt.get_fignums())
    seen: set[Figure] = set()

    def formatter(figure: Figure) -> None:
        """Raise in the first or a later formatted view, with separately tracked figures created by
        the caller and the test.

        Parameters
        ----------
        figure : Figure
            Figure supplied to the formatting hook; the plot invocation owns it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Cleanup owns the complete figure suite even when failure occurs after earlier views
        succeed.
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
    """Build retained one-dimensional geometry with only an independent label mask.

    No inputs.

    Returns
    -------
    ComponentOptimizationResult
        Retained one-dimensional geometry with only an independent label mask.

    Notes
    -----
    The retained interval is [0.2, 0.8]. Only an independent acceptable mask is stored; plotting
    must not require a full evaluation object.
    """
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
    """Retained component samples appear at their evaluated coordinates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Retained global sample rows project onto the selected component coordinates without
    reevaluation.

    Regression: Component evolution plots moving or dropping evaluated design coordinates.
    """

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
    """The series layout draws one figure per component with one panel per iteration.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two components and two iterations give two figures (not four). Each figure holds the
    two panels in iteration order, titled with their one-based iteration, and one legend.

    Regression: Prevent the small-multiples layout from splitting a component over several
    figures or from losing the iteration order of its panels.
    """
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
            titles = [axes.get_title() for axes in figure.axes]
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
    """A three-coordinate figure adds three slice panels unless ``slice_panels`` is False.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The slices fix one coordinate each and draw on two-dimensional axes, so the figure holds
    the surface axes, the legend axes, and three slice axes. ``slice_panels=False`` leaves
    the surface axes and the legend axes.

    Regression: Prevent the slices, which show sample membership that the surface view cannot,
    from disappearing or losing their region area, and keep the option that turns them off.
    """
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
        assert len(plain[0].axes) == 2
    finally:
        for created in (*figures, *plain):
            plt.close(created)


def test_evolution_names_why_a_not_acceptable_sample_lies_inside_the_region() -> None:
    """Not acceptable samples are split by the regions after trimming.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two one-dimensional components keep the interval [0.2, 0.8]. In the figure of component
    1, the not acceptable sample (0.9, 0.5) lies outside its trimmed region, (0.5, 0.9) lies
    inside it but outside the region of component 2, and (0.3, 0.4) lies inside both.

    Regression: Prevent a not acceptable sample inside the drawn region from looking like a
    failed trim, and prevent a sample that every region keeps from being hidden.
    """
    region = PlanarRegion(Box([0], [1])).generated([[0.2], [0.8]])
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
    """Caller styles that replace a default color or label are drawn, not rejected.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A single ``facecolor`` for a surface, a colormap for an evolution state, and a label
    for the interval bars each replace a default that the functions add.

    Regression: Prevent a ``KeyError`` for a single surface face color, a ``ValueError``
    for an evolution colormap, and a duplicate-keyword ``TypeError`` for an interval label.
    """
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
    """Retained samples and their independent mask display both literal coordinates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The explicit mask assigns distinct colors to the literal points 0.2 and 0.8.

    Regression: Prevent evolution colors from ignoring independently retained acceptance labels.
    """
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
    """The evolution grid step and node cap apply to each drawn region state.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The retained component is one-dimensional. The default step 0.001 queries 1,001 nodes,
    so a cap of ten nodes rejects it. The step 0.25 queries five nodes, which the same cap
    admits, and the retained interval [0.2, 0.8] is still drawn.

    Regression: The evolution plot ignores its grid controls and classifies the default grid.
    """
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
    """A grid key in a state option mapping raises ``TypeError`` before any figure is made.

    Parameters
    ----------
    option_name : str
        Name of the state option mapping that receives the grid key.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the two- and three-dimensional evolution paths from passing a grid
    key to Matplotlib, which raises another error type after the grid is classified.

    The retained component is two-dimensional. The grid keys are keywords of
    ``plot_component_evolution``, so the state option mappings hold only graphics properties.
    """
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
    """A slice key in a state option mapping raises ``TypeError`` before any figure is made.

    Parameters
    ----------
    key : str
        Slice key of :func:`plot_region` that the state option mapping receives.
    dimension : int
        Number of coordinates of the retained component.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the two- and three-dimensional evolution paths from passing
    ``dimensions`` or ``fixed_variables`` to Matplotlib, which raises ``AttributeError``.

    The supplied value selects every coordinate in component order, which :func:`plot_region`
    accepts. Every figure shows all coordinates of the component, so a state option mapping
    holds only graphics properties in every dimension.
    """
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
    """The next initial region draws the previous trimmed grid without a new classification.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two iterations retain one two-dimensional region object for every state. With the
    step 0.1, one grid has 121 nodes. Without reuse, the two figures classify five grids
    (two in iteration 0, three in iteration 1). With reuse, every state after the first
    draws the same object as the state before it, so one grid is classified. Both modes
    must draw the same filled paths.

    Regression: The evolution plot classifies the same region grid twice, or reuse changes
    the drawn region.
    """

    class CountingRegion:
        """Delegate a planar region and count the classified rows."""

        def __init__(self, region: PlanarRegion) -> None:
            """Store the delegated region and start the row counter at zero.

            Parameters
            ----------
            region : PlanarRegion
                Region whose bounds, envelope, and labels are used.

            Returns
            -------
            None
                No return value.
            """
            self.region = region
            self.bounds = region.bounds
            self.plot_envelope = region.plot_envelope
            self.rows = 0

        def classify(self, points: FloatArray) -> object:
            """Count the rows and return the labels of the delegated region.

            Parameters
            ----------
            points : FloatArray, shape (n, 2)
                Finite query points.

            Returns
            -------
            object
                The classification record of the delegated region.
            """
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
        assert region.rows == (1 if reuse else 5) * 121
        for figure in figures:
            plt.close(figure)
    assert len(drawn[True]) == len(drawn[False])
    for reused, fresh in zip(drawn[True], drawn[False], strict=True):
        np.testing.assert_array_equal(reused, fresh)


def test_coarse_to_fine_slice_draws_the_full_grid_region_with_fewer_rows() -> None:
    """A coarse-to-fine slice of a polygon region draws the full-grid fill from fewer rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two straight cuts bound the region, x - y >= 0.2 and -(x - 0.5) - 0.3 (y - 0.5) >= 0,
    and the step 0.01 gives 101 x 101 = 10,201 grid nodes over the envelope. The region is
    convex, so a coarse cell whose four corners are inside lies inside, and every label
    change lies in a cell whose corners differ. The coarse grid with factor 4 therefore
    finds every label change. The boundary nodes are classified as on the full grid, so
    both fills have the same paths. Only the coarse nodes and the rows near the boundary are
    classified.

    Regression: The coarse-to-fine option changes the drawn region of a simple shape, or it
    still classifies every node.
    """

    class CountingRegion:
        """Delegate a planar region and count the classified rows."""

        def __init__(self, region: PlanarRegion) -> None:
            """Store the delegated region and start the row counter at zero.

            Parameters
            ----------
            region : PlanarRegion
                Region whose bounds, envelope, and labels are used.

            Returns
            -------
            None
                No return value.
            """
            self.region = region
            self.bounds = region.bounds
            self.plot_envelope = region.plot_envelope
            self.rows = 0

        def classify(self, points: FloatArray) -> object:
            """Count the rows and return the labels of the delegated region.

            Parameters
            ----------
            points : FloatArray, shape (n, 2)
                Finite query points.

            Returns
            -------
            object
                The classification record of the delegated region.
            """
            self.rows += np.asarray(points).shape[0]
            return self.region.classify(points)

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
    """The default policy never creates partial graphics from missing requested evidence.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Preflight checks retained samples, labels, and geometry before any figure is created.

    Regression: Reject missing evolution evidence before creating partial graphics.
    """
    result = evolution_result()
    result = replace(result, iterations=(replace(result.iterations[0], is_acceptable=None),))
    previous = set(plt.get_fignums())
    with pytest.raises(ValueError, match="missing retained evidence"):
        plot_component_evolution(result)
    assert set(plt.get_fignums()) == previous


def test_evolution_partial_policy_reports_missing_evidence() -> None:
    """An explicit partial request warns and renders the available candidate geometry.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A warning identifies the incomplete record while the retained candidate interval remains
    drawable.

    Regression: Warn on partial evolution evidence while rendering available geometry.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The export boundary adds the selected suffix once to the iteration basename. A caller-owned
    figure remains usable when exported figures are closed.

    Regression: Prevent duplicate image suffixes or export cleanup from changing caller graphics.
    """
    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]

    def hide_figure(figure: Figure) -> None:
        """Keep the exported figure hidden through formatting and saving.

        Parameters
        ----------
        figure : Figure
            Figure supplied to the formatting hook; the plot invocation owns it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The export boundary adds each requested format to one iteration basename and closes only
        owned figures.
        """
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
    """Component/iteration output folders are created by the export boundary.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The export boundary creates nested folders while retained observations remain unchanged.

    Regression: Create nested evolution directories without changing observed points.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Exception cleanup releases only the resources created during that plotting call.

    Regression: Formatter failure leaking evolution figures or damaging caller-owned figures.
    """
    caller, axes = plt.subplots()
    axes.plot([0, 1], [2, 3])
    previous = set(plt.get_fignums())

    def failed_formatter(figure: Figure) -> Never:
        """Fail after rendering to exercise exception cleanup.

        Parameters
        ----------
        figure : Figure
            Figure supplied to the formatting hook; the plot invocation owns it. Ignored by this
            controlled callback.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        RuntimeError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        Exception cleanup releases only the resources created during that plotting call.
        """
        del figure
        raise RuntimeError("controlled formatter failure")

    with pytest.raises(RuntimeError, match="controlled formatter failure"):
        plot_component_evolution(evolution_result(), figure_formatter=failed_formatter)
    assert set(plt.get_fignums()) == previous
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(axes.lines[0].get_ydata(), [2, 3], atol=1e-12)


def test_size_purity_callouts_keep_text_off_the_path_and_leaders_off_markers() -> None:
    """Callout text avoids path segments and leaders avoid markers, even in a crowded corner.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The path is the size-purity path of a 20-iteration box run. Its last point lies between
    the consolidation squares above it, the first path segment to its left and below, and the
    right edge of the axes, so every callout position touches something. Protects against the
    regression in which "last, k = 20" was placed on the first path segment: a line through
    text hid words, while a leader beside a marker would only have been a near miss. It also
    protects against a leader through a marker, whose white edge erased that marker. Markers
    whose disk overlaps the ring of the labeled point lie under the ring and are exempt.
    """
    from itertools import pairwise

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
        assert len(callouts) == 4
        callout_indices = {
            "first, $k = 1$": 0,
            "largest, $k = 3$": 2,
            "end of exploration, $k = 14$": 13,
            "last, $k = 20$": 19,
        }
        for callout in callouts:
            box = Text.get_window_extent(callout, renderer)
            inside = (
                (dense[:, 0] > box.x0)
                & (dense[:, 0] < box.x1)
                & (dense[:, 1] > box.y0)
                & (dense[:, 1] < box.y1)
            )
            assert not inside.any(), callout.get_text()
            # The leader in display coordinates, and the markers it must not cross.
            leader = callout.arrow_patch
            assert leader is not None
            ends = leader.get_transform().transform_path(leader.get_path()).vertices
            start, end = ends[0], ends[-1]
            point = path[callout_indices[callout.get_text()]]
            to_pixels = figure.dpi / 72.0
            exempt = np.hypot(*(path - point).T) <= (5.24 + 3.5) * to_pixels
            along = end - start
            fraction = np.clip((path - start) @ along / (along @ along), 0.0, 1.0)
            gaps = np.hypot(*(path - (start + fraction[:, None] * along)).T)
            assert np.all(gaps[~exempt] >= 3.5 * to_pixels), callout.get_text()
    finally:
        plt.close(figure)
