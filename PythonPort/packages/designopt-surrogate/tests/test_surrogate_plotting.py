"""Test surrogate, classifier, data, and learning-progress plots through public geometry.

Coordinate-sum and affine models give formula-based crossings, contours, and planes.
Compare public plot coordinates with those boundaries in one, two, and three free dimensions.
Each test closes the figures it creates and leaves caller figures open.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.testing import assert_allclose
from scipy.spatial import ConvexHull

from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    ActiveLearningSnapshotPolicy,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    LinearSurrogate,
    PolynomialSurrogate,
    Prediction,
    SnapshotMode,
    TopDownActiveLearningResult,
    cross_validate,
    train_svm_classifier,
    train_top_down,
)
from designopt.surrogate.boundary_plotting import plot_surrogate_boundary
from designopt.surrogate.classifier_plotting import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
    plot_classifier_training_data_2d,
    plot_classifier_training_data_3d,
)
from designopt.surrogate.plotting import (
    plot_cross_validation_predictions,
    plot_data_scatter_full,
    plot_surrogate_sections,
    plot_top_down_iteration_progress,
)
from designopt.surrogate.plotting_geometry import _marching_tetrahedra
from designopt.surrogate.top_down import TopDownIteration


def assert_surface_projects_to_polygon(
    surface: Poly3DCollection | Sequence[Poly3DCollection], corners: np.ndarray
) -> None:
    """Check a formula-based planar polygon from two public camera projections.

    The rendered triangle paths must stay inside the expected polygon and
    reach every corner. Two views distinguish spatial coordinates without
    depending on Matplotlib's private storage or triangulation order.
    """
    surfaces = [surface] if isinstance(surface, Poly3DCollection) else list(surface)
    assert surfaces, "the requested boundary has no surface artists"
    axes = surfaces[0].axes
    for elevation, azimuth in ((20.0, 15.0), (40.0, 110.0)):
        axes.view_init(elev=elevation, azim=azimuth)
        axes.figure.canvas.draw()
        paths = [path for item in surfaces for path in item.get_paths()]
        assert paths, "the requested boundary has no rendered geometry"
        actual = np.concatenate([path.vertices for path in paths])
        projected = np.column_stack(proj3d.proj_transform(*corners.T, axes.get_proj())[:2])
        assert np.isfinite(actual).all()
        hull = ConvexHull(projected)
        # Linear level interpolation and projection introduce floating-point roundoff.
        # A projected-coordinate tolerance of 1e-8 is smaller than one displayed pixel.
        assert np.all(actual @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
        for corner in projected:
            assert np.min(np.linalg.norm(actual - corner, axis=1)) < 1e-8
        assert_allclose(actual.min(axis=0), projected.min(axis=0), atol=1e-8, rtol=0.0)
        assert_allclose(actual.max(axis=0), projected.max(axis=0), atol=1e-8, rtol=0.0)


def sum_plane_corners(level: float) -> np.ndarray:
    """Return manually specified unit-cube intersections of the plane x + y + z = level."""
    corners = {
        0.4: [[0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]],
        0.5: [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        1.25: [[1, 0.25, 0], [0.25, 1, 0], [0, 1, 0.25], [0, 0.25, 1], [0.25, 0, 1], [1, 0, 0.25]],
        1.5: [[1, 0.5, 0], [0.5, 1, 0], [0, 1, 0.5], [0, 0.5, 1], [0.5, 0, 1], [1, 0, 0.5]],
    }
    return np.asarray(corners[level], dtype=float)


def assert_sum_contour(contour: QuadContourSet, coordinate_sum: float) -> None:
    """Require a nondegenerate formula-based contour x + y = sum across the unit square."""
    vertices = np.concatenate([path.vertices for path in contour.get_paths()])
    assert vertices.size
    assert_allclose(vertices.sum(axis=1), coordinate_sum, atol=1e-10)
    expected_extent = [max(0.0, coordinate_sum - 1.0), min(1.0, coordinate_sum)]
    assert_allclose([vertices[:, 0].min(), vertices[:, 0].max()], expected_extent, atol=1e-10)


def contours_of(figures: Sequence[Figure]) -> list[QuadContourSet]:
    """Return the contour sets drawn on every axes of the figures."""
    return [
        artist
        for figure in figures
        for axis in figure.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet)
    ]


def surfaces_of(figures: Sequence[Figure], gid: str | None = None) -> list[Poly3DCollection]:
    """Return the surface collections drawn on the figures, optionally with one identifier."""
    return [
        artist
        for figure in figures
        for axis in figure.axes
        for artist in axis.collections
        if isinstance(artist, Poly3DCollection) and (gid is None or artist.get_gid() == gid)
    ]


@dataclass(slots=True)
class CoordinateSumModel:
    """Predict the coordinate sum of each design as a single measure."""

    design_samples: FloatArray

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> CoordinateSumModel:
        """Retain the supplied training designs."""
        self.design_samples = np.asarray(design_samples, dtype=float)
        return self

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the coordinate sum of every queried design."""
        return Prediction(np.sum(np.asarray(design_samples, dtype=float), axis=1, keepdims=True))


@dataclass(slots=True)
class ScaledSumModel:
    """Predict output k (counted from one) as k times the coordinate sum."""

    design_samples: FloatArray
    measures: FloatArray | None = None

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return scaled coordinate sums for every output."""
        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        columns = 2 if self.measures is None else self.measures.shape[1]
        return Prediction(np.column_stack([float(index + 1) * total for index in range(columns)]))


@dataclass
class AffineField:
    """Predict the first coordinate times a response scale."""

    design_samples: np.ndarray
    scale: float = 1.0

    def predict(self, x: np.ndarray) -> Prediction:
        """Return the scaled first coordinate."""
        return Prediction(self.scale * x[:, :1])


class PlanarClassifier:
    """Score designs by their coordinate sum minus half the dimension."""

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        return np.sum(design_samples, axis=1) - design_samples.shape[1] / 2.0


class FirstCoordinateModel:
    """Retain observations and predict the first coordinate with unit uncertainty."""

    def __init__(self) -> None:
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> FirstCoordinateModel:
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FirstCoordinateModel:
        assert self.design_samples is not None and self.measures is not None
        return FirstCoordinateModel().fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        mean = np.asarray(designs, dtype=float)[:, :1]
        return Prediction(mean, np.ones_like(mean))


def single_iteration_result(dimension: int) -> TopDownActiveLearningResult:
    """Build a one-round top-down result for the coordinate sum on the unit cube."""
    train = np.vstack((np.zeros(dimension), np.ones(dimension)))
    model = CoordinateSumModel(train)
    iteration = TopDownIteration(
        iteration=1,
        mode=CandidateMode.LIMIT,
        selected_designs=np.full((1, dimension), 0.5),
        selected_measures=np.array([[0.5 * dimension]]),
        acquisition=np.array([1.0]),
        candidate_selections=(),
        model_before_update=model,
    )
    return TopDownActiveLearningResult(
        model=model,
        design_samples=train,
        measures=np.sum(train, axis=1, keepdims=True),
        lower_limits=np.array([0.5]),
        upper_limits=np.array([1.5]),
        initial_rng_state={},
        iterations=(iteration,),
        design_space=Box(np.zeros(dimension), np.ones(dimension)),
    )


def multi_output_result(dimension: int, rounds: int = 3) -> TopDownActiveLearningResult:
    """Build a result with outputs s and 2s, where s is the coordinate sum.

    Every one of the ``rounds`` records keeps a model snapshot.
    """
    train = np.vstack((np.zeros(dimension), np.ones(dimension)))
    selected = np.full((1, dimension), 0.5)
    selected_total = np.sum(selected, axis=1)
    models = tuple(ScaledSumModel(train) for _ in range(rounds))
    iterations = tuple(
        TopDownIteration(
            iteration=index,
            mode=CandidateMode.LIMIT,
            selected_designs=selected,
            selected_measures=np.column_stack((selected_total, 2.0 * selected_total)),
            acquisition=np.array([1.0]),
            candidate_selections=(),
            model_before_update=model,
        )
        for index, model in enumerate(models, start=1)
    )
    train_total = np.sum(train, axis=1)
    return TopDownActiveLearningResult(
        model=models[-1],
        design_samples=train,
        measures=np.column_stack((train_total, 2.0 * train_total)),
        lower_limits=np.array([0.5, 0.8]),
        upper_limits=np.array([1.5, 2.5]),
        initial_rng_state={},
        iterations=iterations,
        design_space=Box(np.zeros(dimension), np.ones(dimension)),
    )


def test_marching_tetrahedra_preserves_analytic_plane_position_and_area() -> None:
    """A complete extracted plane has unit area and x = 0.25 for every vertex.

    The level-set extraction has its own geometric contract: its triangles tile the
    cut of the cube. The public plots expose only projected paths, so this direct
    test checks the tiling through its exact area.
    """
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
    faces = _marching_tetrahedra(*grids, grids[0], 0.25)
    assert faces
    vertices = np.asarray(faces)
    assert_allclose(vertices[..., 0], 0.25, atol=1e-12)
    assert np.all(vertices >= -1e-12) and np.all(vertices <= 1 + 1e-12)
    edges = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    assert_allclose(np.sum(np.linalg.norm(edges, axis=1) / 2), 1, atol=1e-12)


def test_surrogate_boundary_locates_both_quadratic_roots() -> None:
    """Quadratic interpolation locates both roots of x squared equal to 0.25."""
    x = np.linspace(-1, 1, 10)[:, None]
    model = PolynomialSurrogate(2).fit(x, x**2)
    _, axes = plt.subplots()
    artists = plot_surrogate_boundary(axes, model, 0.25)
    assert artists
    assert all(artist.axes is axes for artist in artists)
    crossings = np.concatenate([artist.get_xdata() for artist in artists])
    # Linear interpolation on a 100-node grid gives O(h^2) root error for grid spacing h.
    assert_allclose(np.sort(crossings), [-0.5, 0.5], atol=2e-4, rtol=0)


@pytest.mark.parametrize("options,expected_y", [({"y_value": 2.5}, 2.5), ({}, 0.0)])
def test_one_dimensional_boundary_uses_the_requested_or_default_y_value(
    options: dict[str, float], expected_y: float
) -> None:
    """The crossing of y = x with the level 0.5 is drawn at x = 0.5 and the requested height."""
    _, axes = plt.subplots()
    artists = plot_surrogate_boundary(
        axes, CoordinateSumModel(np.array([[0.0], [1.0]])), 0.5, **options
    )
    boundary = next(artist for artist in artists if hasattr(artist, "get_ydata"))
    horizontal = np.asarray(boundary.get_xdata(), dtype=float)
    vertical = np.asarray(boundary.get_ydata(), dtype=float)
    assert horizontal.size > 0
    assert vertical.shape == horizontal.shape
    assert_allclose(horizontal, 0.5, atol=1e-12)
    assert_allclose(vertical, expected_y, atol=1e-12)


def test_surrogate_boundary_returns_usable_contour_and_interpolated_root() -> None:
    """A two-dimensional contour is drawn, and a root on a grid node appears once."""
    model = LinearSurrogate().fit(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 1.0, 1.0])
    )
    axis = Figure().subplots()
    handles = plot_surrogate_boundary(axis, model, 0.5, interpolation_points=8)
    assert handles and handles[0].axes is axis
    assert any(path.vertices.size for path in handles[0].get_paths())
    one = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    line = plot_surrogate_boundary(axis, one, 0.5, interpolation_points=3)[0]
    assert_allclose(line.get_xdata(), [0.5], atol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_affine_boundary_root_is_independent_of_response_scale(scale: float) -> None:
    """Off-grid roots remain at x = 0 despite sign-product underflow or overflow."""
    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes, AffineField(np.array([[-1.0], [1.0]]), scale), 0.0, interpolation_points=4
    )
    assert_allclose(artists[0].get_xdata(), [0.0], atol=1e-12)


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1)])
def test_boundary_fixed_slice_accepts_vector_orientations(shape: tuple[int, ...]) -> None:
    """With fixed coordinates 0.1 and 0.2, the sum 0.75 has its root at x = 0.45."""
    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes,
        CoordinateSumModel(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])),
        0.75,
        fixed_variables=np.array([np.nan, 0.1, 0.2]).reshape(shape),
        interpolation_points=4,
    )
    assert_allclose(artists[0].get_xdata(), [0.45], atol=1e-12)


@pytest.mark.parametrize("dimension,displayed_sum,resolution", [(3, 1.5, 6), (4, 1.25, 5)])
def test_three_free_dimensions_preserve_unrestricted_and_fixed_planes(
    dimension: int, displayed_sum: float, resolution: int
) -> None:
    """Render the sum plane 1.5 with and without a fixed fourth coordinate.

    Fixing the fourth coordinate at 0.25 reduces the displayed coordinate sum
    from 1.5 to 1.25. Both planes must retain their extent and supplied style.
    """

    class FixedSliceModel(CoordinateSumModel):
        """Reject queries outside the caller's fixed quarter-unit slice."""

        def predict(self, design_samples: FloatArray) -> Prediction:
            """Evaluate the coordinate sum on the requested fixed slice."""
            assert_allclose(design_samples[:, 3], 0.25, atol=1e-12)
            return CoordinateSumModel.predict(self, design_samples)

    samples = np.array([np.zeros(dimension), np.ones(dimension)])
    model = CoordinateSumModel(samples) if dimension == 3 else FixedSliceModel(samples)
    options = (
        {} if dimension == 3 else {"fixed_variables": np.array([np.nan, np.nan, np.nan, 0.25])}
    )
    axes = plt.figure().add_subplot(projection="3d")
    artists = plot_surrogate_boundary(
        axes,
        model,
        1.5,
        interpolation_points=resolution,
        facecolor="red",
        edgecolor="none",
        **options,
    )
    surfaces = [artist for artist in artists if isinstance(artist, Poly3DCollection)]
    assert surfaces
    for surface in surfaces:
        assert surface.axes is axes
        colors = surface.get_facecolor()[:, :3]
        assert colors.size > 0
        assert_allclose(colors, np.broadcast_to([1.0, 0.0, 0.0], colors.shape), atol=1e-12)
        assert np.asarray(surface.get_edgecolor()).size == 0
    assert_surface_projects_to_polygon(surfaces, sum_plane_corners(displayed_sum))


def test_more_than_three_free_dimensions_are_rejected() -> None:
    """Four free variables exceed the supported plotting dimensions and raise an error."""
    model = CoordinateSumModel(np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))
    axes = plt.figure().add_subplot(projection="3d")
    with pytest.raises(ValueError):
        plot_surrogate_boundary(axes, model, 1.5, interpolation_points=3)


def test_boundary_failure_preserves_existing_artists_on_borrowed_axes() -> None:
    """An invalid artist option cannot destroy the caller's plotted data."""
    axes = Figure().subplots()
    sentinel = axes.plot([0.0, 1.0], [1.0, 0.0])[0]
    with pytest.raises(AttributeError):
        plot_surrogate_boundary(
            axes,
            AffineField(np.array([[-1.0], [1.0]])),
            0.0,
            interpolation_points=4,
            invalid_artist_option=1,
        )
    assert sentinel.axes is axes
    assert_allclose(sentinel.get_ydata(), [1.0, 0.0], atol=1e-12)


def test_classifier_two_dimensional_contour_lies_on_the_affine_level() -> None:
    """A three-by-three grid of the score x places the 0.25 contour at x = 0.25."""

    @dataclass
    class FirstCoordinateScore:
        design_samples: FloatArray

        def decision_function(self, designs: FloatArray) -> FloatArray:
            return designs[:, 0]

    figure = Figure()
    FigureCanvasAgg(figure)
    field = FirstCoordinateScore(np.array([[0.0, 0.0], [1.0, 1.0]]))
    contour = plot_classifier_decision_boundary_2d(
        figure.subplots(), field, field.design_samples, resolution=3, level=0.25
    )
    assert contour
    segments = contour[0].allsegs[0]  # type: ignore[attr-defined]
    assert segments
    assert_allclose(np.concatenate(segments)[:, 0], 0.25, atol=1e-12)


def test_two_dimensional_classifier_boundary_returns_configured_artists() -> None:
    """The supplied plotting style preserves the contour where coordinate sums equal one."""
    _, axes = plt.subplots()
    artists = plot_classifier_decision_boundary_2d(
        axes,
        PlanarClassifier(),
        [[0.0, 0.0], [1.0, 1.0]],
        resolution=31,
        colors=[(0.2, 0.4, 0.6)],
        linewidths=2.0,
    )
    assert artists
    assert all(isinstance(artist, Collection) for artist in artists)
    for artist in artists:
        vertices = np.concatenate([path.vertices for path in artist.get_paths()])
        assert np.ptp(vertices[:, 0]) > 0.9
        assert_allclose(vertices.sum(axis=1), 1.0, atol=1e-10)
        assert_allclose(artist.get_edgecolor(), [[0.2, 0.4, 0.6, 1.0]], atol=1e-12)
        assert_allclose(artist.get_linewidths(), 2.0, atol=1e-12)


def test_three_dimensional_classifier_boundary_returns_surface_collection() -> None:
    """A styled surface retains its unit-cube sum plane on borrowed axes."""
    axes = plt.figure().add_subplot(projection="3d")
    axes.view_init(elev=11.0, azim=23.0)
    surface = plot_classifier_decision_boundary_3d(
        axes,
        PlanarClassifier(),
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        resolution=9,
        facecolor=(0.3, 0.5, 0.7),
        alpha=0.25,
        edgecolor="none",
    )
    assert isinstance(surface, Poly3DCollection)
    assert surface in axes.collections
    axes.figure.canvas.draw()
    assert len(surface.get_paths()) > 0
    assert_allclose(
        surface.get_facecolor(),
        np.broadcast_to([0.3, 0.5, 0.7, 0.25], surface.get_facecolor().shape),
        atol=1e-12,
    )
    assert_surface_projects_to_polygon(surface, sum_plane_corners(1.5))


@pytest.mark.parametrize(
    "origin,scale,score_scale",
    [(0.0, 1.0, 1.0), (1e6, 1.0, 1.0), (0.0, 1e-8, 1.0), (0.0, 1.0, 1e-200)],
)
def test_three_dimensional_boundaries_survive_translation_and_scaling(
    origin: float, scale: float, score_scale: float
) -> None:
    """Preserve the location and full extent of translated and scaled affine planes.

    The zero score occurs at normalized x = 0.5. Tiny scores make products of
    same-sign corner scores underflow, which must not create extra crossings.
    """
    samples = origin + scale * np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    corners = origin + scale * np.array(
        [[0.5, 0.0, 0.0], [0.5, 0.0, 1.0], [0.5, 1.0, 0.0], [0.5, 1.0, 1.0]]
    )

    class Plane:
        """Expose the analytic score for the normalized x = 0.5 plane."""

        def decision_function(self, points: np.ndarray) -> np.ndarray:
            """Return scaled signed distance along the normalized x coordinate."""
            return score_scale * ((points[:, 0] - origin) / scale - 0.5)

    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    surface = plot_classifier_decision_boundary_3d(axis, Plane(), samples, resolution=4)
    assert surface.axes is axis
    assert_surface_projects_to_polygon(surface, corners)


def test_bad_score_shape_is_rejected() -> None:
    """A score function that returns one row too few is rejected."""

    class BadClassifier:
        def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
            return np.ones((design_samples.shape[0] - 1, 1))

    _, axes = plt.subplots()
    with pytest.raises(ValueError):
        plot_classifier_decision_boundary_2d(
            axes, BadClassifier(), [[0.0, 0.0], [1.0, 1.0]], resolution=5
        )


def test_real_classifier_training_composes_with_boundary_plotting() -> None:
    """Fit square-corner labels and render their separating line at x = 0.5.

    The symmetric training data place the linear support-vector machine (SVM)
    boundary halfway between the two x coordinates.
    """
    samples = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    classifier = train_svm_classifier(
        samples, samples[:, 0] > 0.5, two_class_options={"kernel": "linear"}
    )
    np.testing.assert_array_equal(classifier.predict(samples).labels, [False, False, True, True])
    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    handles = plot_classifier_decision_boundary_2d(axis, classifier, samples, resolution=8)
    assert handles and all(handle.axes is axis for handle in handles)
    vertices = np.concatenate([path.vertices for handle in handles for path in handle.get_paths()])
    assert vertices.size
    assert_allclose(vertices[:, 0], 0.5, atol=1e-10)
    assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-10)
    assert classifier.support_vectors_.shape[1] == 2
    assert classifier.support_vectors_.size
    assert all(tuple(row) in {tuple(x) for x in samples} for row in classifier.support_vectors_)


def test_training_points_and_support_vectors_plot_in_two_and_three_dimensions() -> None:
    """The SVM training-data routes keep true labels, false labels, and support points distinct.

    Support vectors are selected training points that define the fitted SVM boundary.
    """
    samples_2d = np.array([[0.0, 0.0], [1.0, 1.0], [0.4, 0.6]])
    labels = np.array([False, True, True])
    _, axes_2d = plt.subplots()
    artists_2d = plot_classifier_training_data_2d(
        axes_2d, PlanarClassifier(), samples_2d, labels, support_vectors=samples_2d[[2]]
    )
    for artist, expected in zip(
        artists_2d, ([[1.0, 1.0], [0.4, 0.6]], [[0.0, 0.0]], [[0.4, 0.6]]), strict=True
    ):
        assert_allclose(np.column_stack(artist.get_data()), expected, atol=1e-12)
    samples_3d = np.column_stack((samples_2d, [0.0, 1.0, 0.5]))
    axes_3d = plt.figure().add_subplot(projection="3d")
    artists_3d = plot_classifier_training_data_3d(
        axes_3d, PlanarClassifier(), samples_3d, labels, support_vectors=samples_3d[[2]]
    )
    for artist, expected in zip(
        artists_3d,
        ([[1.0, 1.0, 1.0], [0.4, 0.6, 0.5]], [[0.0, 0.0, 0.0]], [[0.4, 0.6, 0.5]]),
        strict=True,
    ):
        assert_allclose(np.column_stack(artist.get_data_3d()), expected, atol=1e-12)


def test_training_plot_option_precedence_and_support_coordinates() -> None:
    """Per-series styles override overall styles without moving support vectors."""
    _, axes = plt.subplots()
    true_artist, false_artist, support_artist = plot_classifier_training_data_2d(
        axes,
        PlanarClassifier(),
        np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]]),
        np.array([False, True, True]),
        support_vectors=np.array([[10.0, 20.0], [12.0, 23.0]]),
        overall_options={"marker": "x"},
        true_options={"color": (0.25, 0.5, 0.75)},
        support_options={"markersize": 9},
    )
    assert_allclose(true_artist.get_xdata(), [1.0, 3.0])
    assert_allclose(false_artist.get_xdata(), [0.0])
    assert_allclose(support_artist.get_xdata(), [10.0, 12.0])
    assert_allclose(support_artist.get_ydata(), [20.0, 23.0])
    assert true_artist.get_marker() == "x"
    assert_allclose(true_artist.get_color(), [0.25, 0.5, 0.75])
    assert_allclose(support_artist.get_markersize(), 9, rtol=0.0, atol=1e-12)


def test_data_cross_validation_and_section_plots_show_the_affine_data() -> None:
    """Scatter, held-out prediction, and section plots all reproduce y = 2x + 3."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = 2.0 * x + 3.0
    model = LinearSurrogate().fit(x, y)
    validation = cross_validate(
        LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(0)
    )
    scatter = plot_data_scatter_full(x, y, scatter_options={"gid": "observations"})
    validation_plot = plot_cross_validation_predictions(
        validation, scatter_options={"gid": "held-out"}
    )
    sections = plot_surrogate_sections(model, line_options={"gid": "response-section"})

    def collections(figure: Figure, gid: str) -> list[Collection]:
        return [a for axis in figure.axes for a in axis.collections if a.get_gid() == gid]

    data_artists = collections(scatter, "observations")
    assert data_artists
    for artist in data_artists:
        # In the upper scatter matrix, plot response horizontally and design vertically.
        assert_allclose(artist.get_offsets(), np.column_stack((y[:, 0], x[:, 0])), atol=1e-12)
    cv_artists = collections(validation_plot, "held-out")
    assert cv_artists
    for artist in cv_artists:
        assert_allclose(artist.get_offsets(), np.column_stack((y[:, 0], y[:, 0])), atol=1e-12)
    lines = [
        line
        for axis in sections.axes
        for line in axis.lines
        if line.get_gid() == "response-section"
    ]
    assert lines
    for line in lines:
        assert np.ptp(line.get_xdata()) > 1.0
        assert_allclose(line.get_ydata(), 2.0 * line.get_xdata() + 3.0, atol=1e-12)


def test_section_plot_renders_analytic_output_values() -> None:
    """The third output's section through the center is 3 * (x + 0.5)."""
    train = np.array([[0.0, 0.0], [1.0, 1.0]])
    total = np.sum(train, axis=1)
    model = ScaledSumModel(train, np.column_stack((total, 2.0 * total, 3.0 * total)))
    figure = plot_surrogate_sections(
        model, interpolation_points=5, line_options={"gid": "predicted-section"}
    )
    lines = [
        line for axis in figure.axes for line in axis.lines if line.get_gid() == "predicted-section"
    ]
    assert lines
    assert any(
        np.allclose(line.get_ydata(), 3.0 * (line.get_xdata() + 0.5), atol=1e-10)
        and np.ptp(line.get_xdata()) > 0.5
        for line in lines
    )


def test_failed_section_predictions_do_not_leak_figures() -> None:
    """A failed plot closes the figures that the plotting function created."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    class Broken:
        design_samples = model.design_samples
        measures = model.measures

        def predict(self, designs: np.ndarray) -> object:
            raise ValueError("prediction failure")

    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="prediction"):
        plot_surrogate_sections(Broken())
    assert set(plt.get_fignums()) == before


def test_two_dimensional_progress_draws_both_limit_contours() -> None:
    """The limits 0.5 and 1.5 become the contours x + y = 0.5 and x + y = 1.5."""
    contours = contours_of(
        plot_top_down_iteration_progress(single_iteration_result(2), interpolation_points=8)
    )
    for level in (0.5, 1.5):
        selected = [contour for contour in contours if np.allclose(contour.levels, [level])]
        assert selected
        for contour in selected:
            assert_sum_contour(contour, level)


def test_three_dimensional_progress_draws_both_limit_boundaries() -> None:
    """Finite lower and upper limits become isosurfaces with their own artist options.

    An isosurface contains points with the same predicted response.
    """
    figures = plot_top_down_iteration_progress(
        single_iteration_result(3),
        isosurface_points=6,
        lower_boundary_options={"gid": "lower-limit"},
        upper_boundary_options={"gid": "upper-limit"},
    )
    surfaces = surfaces_of(figures)
    assert surfaces
    assert all(np.all(np.isfinite(surface.get_facecolor())) for surface in surfaces)
    for role, level in (("lower-limit", 0.5), ("upper-limit", 1.5)):
        selected = surfaces_of(figures, role)
        assert selected
        assert_surface_projects_to_polygon(selected, sum_plane_corners(level))


def test_two_dimensional_progress_plot_renders_multi_output_histories() -> None:
    """Each output keeps its own boundaries: 0.8 and 2.5 on 2s are the sums 0.4 and 1.25."""
    contours = contours_of(
        plot_top_down_iteration_progress(
            multi_output_result(2), interpolation_points=6, isosurface_points=5
        )
    )
    for response_level, coordinate_sum in ((0.5, 0.5), (1.5, 1.5), (0.8, 0.4), (2.5, 1.25)):
        selected = [c for c in contours if np.allclose(c.levels, [response_level])]
        assert selected
        for contour in selected:
            assert_sum_contour(contour, coordinate_sum)


def test_three_dimensional_progress_plot_renders_multi_output_histories() -> None:
    """Every response figure pairs one output's limits; both outputs appear among figures.

    One retained snapshot gives one figure per output, which keeps the isosurface work small.
    """
    figures = plot_top_down_iteration_progress(
        multi_output_result(3, rounds=1),
        interpolation_points=6,
        isosurface_points=5,
        lower_boundary_options={"gid": "lower-limit"},
        upper_boundary_options={"gid": "upper-limit"},
    )
    observed_pairs = set()
    for figure in figures:
        lower = surfaces_of([figure], "lower-limit")
        upper = surfaces_of([figure], "upper-limit")
        assert lower and upper
        for lower_sum, upper_sum in ((0.5, 1.5), (0.4, 1.25)):
            try:
                assert_surface_projects_to_polygon(lower, sum_plane_corners(lower_sum))
                assert_surface_projects_to_polygon(upper, sum_plane_corners(upper_sum))
            except AssertionError:
                continue
            observed_pairs.add((lower_sum, upper_sum))
            break
        else:
            pytest.fail("a response figure lost its paired analytic boundaries")
    assert {(0.5, 1.5), (0.4, 1.25)} <= observed_pairs


def test_isosurface_points_are_validated() -> None:
    """A degenerate isosurface grid is rejected before any prediction."""
    with pytest.raises(ValueError):
        plot_top_down_iteration_progress(single_iteration_result(3), isosurface_points=1)


@pytest.mark.parametrize(
    "domain,expected", [("training", [0.2, 0.8]), ("design_space", [0.0, 1.0])]
)
def test_two_dimensional_progress_contour_uses_the_explicit_plot_domain(
    domain: str, expected: list[float]
) -> None:
    """The displayed plane extent reflects training bounds or the full box."""
    result = train_top_down(
        LinearSurrogate,
        lambda x: x[:, :1],
        np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]]),
        Box([0.0, 0.0], [1.0, 1.0]),
        lower_limits=np.array([0.5]),
        upper_limits=np.array([0.6]),
        iterations=1,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS),
        limit_strategy=lambda request: CandidateSelection(np.array([[0.4, 0.4]]), np.array([0.0])),
    )
    figures = plot_top_down_iteration_progress(result, plot_domain=domain, interpolation_points=5)
    contours = contours_of(figures[:1])
    assert contours
    vertices = np.concatenate(
        [path.vertices for contour in contours for path in contour.get_paths()]
    )
    assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], expected, atol=1e-10)


def test_top_down_progress_plot_renders_model_boundaries_and_sample_sets() -> None:
    """The retained first-coordinate model has vertical limits and distinct sample sets."""

    def strategy(request: CandidateRequest) -> CandidateSelection:
        return CandidateSelection(np.array([[0.5, 0.5]]), np.array([1.0]))

    result = train_top_down(
        FirstCoordinateModel,
        lambda designs: np.sum(designs, axis=1, keepdims=True),
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        Box(np.zeros(2), np.ones(2)),
        lower_limits=0.25,
        upper_limits=0.75,
        iterations=1,
        limit_strategy=strategy,
        individual_limit_cadence=2,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS),
    )
    figures = plot_top_down_iteration_progress(
        result,
        interpolation_points=8,
        training_options={"gid": "training"},
        evaluated_options={"gid": "selected"},
    )
    assert figures
    for figure in figures:
        collections = [artist for axis in figure.axes for artist in axis.collections]
        for identifier, expected in (
            ("training", [[0.0, 0.0], [1.0, 1.0]]),
            ("selected", [[0.5, 0.5]]),
        ):
            artist = next(item for item in collections if item.get_gid() == identifier)
            assert_allclose(artist.get_offsets(), expected, atol=1e-12)
        contours = [item for item in collections if isinstance(item, QuadContourSet)]
        for limit in (0.25, 0.75):
            contour = next(item for item in contours if np.isclose(item.levels[0], limit))
            vertices = np.vstack([path.vertices for path in contour.get_paths()])
            assert vertices.shape[0] > 0
            assert_allclose(vertices[:, 0], limit, atol=1e-12)
            assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-12)


def test_top_down_progress_plot_requires_explicit_model_snapshots() -> None:
    """Progress plotting explains how to opt into its memory-heavy history."""
    result = train_top_down(
        FirstCoordinateModel,
        lambda designs: np.sum(designs, axis=1, keepdims=True),
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        Box(np.zeros(2), np.ones(2)),
        lower_limits=0.5,
        upper_limits=1.5,
        iterations=1,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.5, 0.5]]), np.array([1.0])),
        individual_limit_cadence=2,
    )
    assert result.iterations[0].model_before_update is None
    assert result.iterations[0].model_parameters_before_update is None
    assert result.snapshot_policy.mode is SnapshotMode.METRICS_ONLY
    with pytest.raises(ValueError, match="snapshot_policy"):
        plot_top_down_iteration_progress(result, interpolation_points=8)
