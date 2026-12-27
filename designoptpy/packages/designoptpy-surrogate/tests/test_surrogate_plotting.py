# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test surrogate, classifier, data, and learning-progress plots through public geometry.

Analytic models give formula-based boundaries that the plotted coordinates must match.
"""

from __future__ import annotations

import os
import random
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Never, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection, PathCollection
from matplotlib.colors import to_rgb
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3D, Poly3DCollection
from numpy.testing import assert_allclose
from scipy.spatial import ConvexHull

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    ActiveLearningSnapshotPolicy,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    CrossValidationResult,
    GaussianProcessSurrogate,
    LinearSurrogate,
    MissingModelSnapshotWarning,
    PolynomialSurrogate,
    Prediction,
    SnapshotMode,
    TopDownActiveLearningResult,
    cross_validate,
    train_svm_classifier,
    train_top_down,
)
from designoptpy.surrogate.boundary_plotting import plot_surrogate_boundary
from designoptpy.surrogate.classifier_plotting import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
    plot_classifier_slices,
    plot_classifier_training_data_2d,
    plot_classifier_training_data_3d,
)
from designoptpy.surrogate.model_protocols import MeasureSelection
from designoptpy.surrogate.plotting import (
    plot_cross_validation_predictions,
    plot_data_scatter_full,
    plot_surrogate_sections,
    plot_top_down_iteration_progress,
    plot_top_down_learning_history,
)
from designoptpy.surrogate.top_down import AcquisitionModel, TopDownIteration


def assert_surface_projects_to_polygon(
    surface: Poly3DCollection | Sequence[Poly3DCollection], corners: np.ndarray
) -> None:
    """Check that a surface projects onto the expected planar polygon in two camera views."""
    surfaces = [surface] if isinstance(surface, Poly3DCollection) else list(surface)
    assert surfaces, "the requested boundary has no surface artists"
    axes = surfaces[0].axes
    # The rendered paths must stay inside the projected polygon and reach every corner.
    # Two views separate the three coordinates without reading private Matplotlib storage.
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
    """Return the unit-cube corners of x + y + z = level, for level 0.4, 0.5, 1.25, or 1.5."""
    corners = {
        0.4: [[0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]],
        0.5: [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        1.25: [[1, 0.25, 0], [0.25, 1, 0], [0, 1, 0.25], [0, 0.25, 1], [0.25, 0, 1], [1, 0, 0.25]],
        1.5: [[1, 0.5, 0], [0.5, 1, 0], [0, 1, 0.5], [0, 0.5, 1], [0.5, 0, 1], [1, 0, 0.5]],
    }
    return np.asarray(corners[level], dtype=float)


def assert_sum_contour(contour: QuadContourSet, coordinate_sum: float) -> None:
    """Require a nondegenerate contour on x + y = coordinate_sum across the unit square."""
    vertices = np.concatenate([path.vertices for path in contour.get_paths()])
    assert vertices.size
    assert_allclose(vertices.sum(axis=1), coordinate_sum, atol=1e-10)
    expected_extent = [max(0.0, coordinate_sum - 1.0), min(1.0, coordinate_sum)]
    assert_allclose([vertices[:, 0].min(), vertices[:, 0].max()], expected_extent, atol=1e-10)


def contours_of(figures: Sequence[Figure]) -> list[QuadContourSet]:
    """Return the line contour sets on every axes of the figures, without filled contours."""
    return [
        artist
        for figure in figures
        for axis in figure.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet) and not artist.filled
    ]


def surfaces_of(figures: Sequence[Figure], gid: str | None = None) -> list[Poly3DCollection]:
    """Return the surface collections on the figures; a gid keeps only that group."""
    return [
        artist
        for figure in figures
        for axis in figure.axes
        for artist in axis.collections
        if isinstance(artist, Poly3DCollection) and (gid is None or artist.get_gid() == gid)
    ]


class _PlotSnapshot:
    """Reject retraining while a plot reads a fixed model snapshot."""

    measures: FloatArray | None = None

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Never:
        """A plot must use the stored model."""
        raise AssertionError("plot attempted to fit a snapshot")

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Never:
        """A plot must preserve the state of the model."""
        raise AssertionError("plot attempted to update a snapshot")


@dataclass(slots=True)
class CoordinateSumModel(_PlotSnapshot):
    """Predict the coordinate sum of each design as a single measure."""

    design_samples: FloatArray

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the coordinate sum of every queried design."""
        return Prediction(np.sum(np.asarray(design_samples, dtype=float), axis=1, keepdims=True))


@dataclass(slots=True)
class ScaledSumModel(_PlotSnapshot):
    """Predict output k (counted from one) as k times the coordinate sum."""

    design_samples: FloatArray
    measures: FloatArray | None = None

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return output k as k times the coordinate sum of every queried design."""
        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        columns = 2 if self.measures is None else self.measures.shape[1]
        return Prediction(np.column_stack([float(index + 1) * total for index in range(columns)]))


@dataclass
class AffineField:
    """Predict the first coordinate times a response scale."""

    design_samples: np.ndarray
    scale: float = 1.0
    measures: FloatArray | None = None

    def predict(self, x: np.ndarray) -> Prediction:
        """Return the scaled first coordinate."""
        return Prediction(self.scale * x[:, :1])


class PlanarClassifier:
    """Score designs by their coordinate sum minus half the dimension."""

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        """Return the coordinate sum minus half the dimension as the signed score."""
        return np.asarray(np.sum(design_samples, axis=1) - design_samples.shape[1] / 2.0)


class RowCountingSumModel(CoordinateSumModel):
    """Predict the coordinate sum as one measure and record the rows of every call."""

    def __init__(self, design_samples: FloatArray) -> None:
        """Store the training designs and start an empty call record."""
        super().__init__(np.asarray(design_samples, dtype=float))
        self.calls: list[int] = []

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Record the row count of the call and return the coordinate sum of each row."""
        self.calls.append(len(design_samples))
        return super().predict(design_samples)


class RowCountingPlanarClassifier(PlanarClassifier):
    """Score designs as :class:`PlanarClassifier` and record the rows of every call."""

    def __init__(self) -> None:
        """Start an empty call record."""
        self.calls: list[int] = []

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        """Record the row count of the call and return the planar scores."""
        self.calls.append(design_samples.shape[0])
        return super().decision_function(design_samples)


class FirstCoordinateModel:
    """Retain observations and predict the first coordinate with unit uncertainty."""

    def __init__(self) -> None:
        """Start with no retained designs or measures."""
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> FirstCoordinateModel:
        """Copy the supplied designs and retain their measures."""
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FirstCoordinateModel:
        """Return a new model with the previous and the supplied observations."""
        assert self.design_samples is not None and self.measures is not None
        return FirstCoordinateModel().fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the first coordinate as the mean with unit standard deviation."""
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
    """Build a result with outputs s and 2s, s the coordinate sum, and a snapshot per round."""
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


def _boundary_x(artist: Artist) -> np.ndarray:
    """Return the crossing coordinates of a one-dimensional boundary line."""
    assert isinstance(artist, Line2D)
    return np.asarray(artist.get_xdata())


def test_surrogate_boundary_locates_both_quadratic_roots() -> None:
    """The one-dimensional boundary of x**2 = 0.25 shows both analytic roots."""
    x = np.linspace(-1, 1, 10)[:, None]
    model = PolynomialSurrogate(2).fit(x, x**2)
    _, axes = plt.subplots()
    artists = plot_surrogate_boundary(axes, model, 0.25)
    assert artists
    assert all(artist.axes is axes for artist in artists)
    crossings = np.concatenate([_boundary_x(artist) for artist in artists])
    # Linear interpolation on a 100-node grid gives O(h^2) root error for grid spacing h.
    assert_allclose(np.sort(crossings), [-0.5, 0.5], atol=2e-4, rtol=0)


class _BoundaryOptions(TypedDict, total=False):
    """Boundary parameters that these cases can omit to exercise defaults."""

    y_value: float
    fixed_variables: np.ndarray


@pytest.mark.parametrize("options,expected_y", [({"y_value": 2.5}, 2.5), ({}, 0.0)])
def test_one_dimensional_boundary_uses_the_requested_or_default_y_value(
    options: _BoundaryOptions, expected_y: float
) -> None:
    """A one-dimensional crossing is drawn at the requested y_value or the default height 0."""
    _, axes = plt.subplots()
    artists = plot_surrogate_boundary(
        axes, CoordinateSumModel(np.array([[0.0], [1.0]])), 0.5, **options
    )
    boundary = next(artist for artist in artists if isinstance(artist, Line2D))
    horizontal = np.asarray(boundary.get_xdata(), dtype=float)
    vertical = np.asarray(boundary.get_ydata(), dtype=float)
    assert horizontal.size > 0
    assert vertical.shape == horizontal.shape
    assert_allclose(horizontal, 0.5, atol=1e-12)
    assert_allclose(vertical, expected_y, atol=1e-12)


def test_surrogate_boundary_returns_usable_contour_and_interpolated_root() -> None:
    """A two-dimensional boundary returns a usable contour and a grid-node root appears once."""
    model = LinearSurrogate().fit(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 1.0, 1.0])
    )
    axis = Figure().subplots()
    handles = plot_surrogate_boundary(axis, model, 0.5, interpolation_points=8)
    assert handles and handles[0].axes is axis
    assert isinstance(handles[0], QuadContourSet)
    assert any(np.asarray(path.vertices).size for path in handles[0].get_paths())
    one = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    line = plot_surrogate_boundary(axis, one, 0.5, interpolation_points=3)[0]
    assert_allclose(_boundary_x(line), [0.5], atol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_affine_boundary_root_is_independent_of_response_scale(scale: float) -> None:
    """Off-grid roots stay at x = 0 for tiny and huge affine response scales."""
    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes, AffineField(np.array([[-1.0], [1.0]]), scale), 0.0, interpolation_points=4
    )
    assert_allclose(_boundary_x(artists[0]), [0.0], atol=1e-12)


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1)])
def test_boundary_fixed_slice_accepts_vector_orientations(shape: tuple[int, ...]) -> None:
    """Fixed-coordinate vectors of any orientation give the same boundary location."""
    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes,
        CoordinateSumModel(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])),
        0.75,
        fixed_variables=np.array([np.nan, 0.1, 0.2]).reshape(shape),
        interpolation_points=4,
    )
    # The fixed coordinates sum to 0.3, so the total 0.75 has its root at x = 0.45.
    assert_allclose(_boundary_x(artists[0]), [0.45], atol=1e-12)


@pytest.mark.parametrize("dimension,displayed_sum,resolution", [(3, 1.5, 6), (4, 1.25, 5)])
def test_three_free_dimensions_preserve_unrestricted_and_fixed_planes(
    dimension: int, displayed_sum: float, resolution: int
) -> None:
    """Three-dimensional sum planes keep their extent and style, with and without a fixed slice."""

    class FixedSliceModel(CoordinateSumModel):
        """Reject queries outside the caller's fixed quarter-unit slice."""

        def predict(self, design_samples: FloatArray) -> Prediction:
            """Evaluate the coordinate sum on the requested fixed slice."""
            assert_allclose(design_samples[:, 3], 0.25, atol=1e-12)
            return CoordinateSumModel.predict(self, design_samples)

    samples = np.array([np.zeros(dimension), np.ones(dimension)])
    model = CoordinateSumModel(samples) if dimension == 3 else FixedSliceModel(samples)
    # Fixing the fourth coordinate at 0.25 lowers the displayed plane from sum 1.5 to 1.25.
    options: _BoundaryOptions = (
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


def test_isosurface_points_set_only_the_three_dimensional_grid() -> None:
    """``isosurface_points=3`` predicts a 3 x 3 x 3 grid; the default surface is unchanged."""

    class CountingSumModel(CoordinateSumModel):
        """Record the number of predicted rows of each call."""

        rows: list[int]

        def predict(self, design_samples: FloatArray) -> Prediction:
            """Record the row count and return the coordinate sum."""
            self.rows.append(np.asarray(design_samples).shape[0])
            return CoordinateSumModel.predict(self, design_samples)

    model = CountingSumModel(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    model.rows = []
    axes = plt.figure().add_subplot(projection="3d")
    plot_surrogate_boundary(axes, model, 1.5, interpolation_points=6, isosurface_points=3)
    plot_surrogate_boundary(axes, model, 1.5, interpolation_points=6)
    assert model.rows == [27, 216]
    with pytest.raises(ValueError, match="isosurface_points"):
        plot_surrogate_boundary(axes, model, 1.5, isosurface_points=1)


class FirstOutputOnlyModel:
    """Predict output 0 as the first coordinate; a prediction of every output fails."""

    design_samples = np.array([[0.0], [1.0]])
    measures = np.array([[0.0, 0.0], [1.0, 1.0]])

    def predict(self, design_samples: FloatArray) -> Never:
        """Fail as a model whose output 1 cannot be predicted."""
        raise ValueError("output 1 is unavailable")

    def predict_selected(
        self, design_samples: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Return the first coordinate as the prediction of output 0."""
        assert measure_index == 0
        return Prediction(np.asarray(design_samples, dtype=float)[:, :1].copy())


def overflowing_second_output_gp() -> GaussianProcessSurrogate:
    """Fit a two-output Gaussian process (GP) whose output 1 mean, 1e150 * x, overflows far out."""
    x = np.linspace(0.0, 1.0, 6)[:, None]
    # Near x = 1e160, a prediction of output 1 raises "prediction mean is not finite".
    return GaussianProcessSurrogate(
        basis="linear",
        length_scale=0.5,
        signal_standard_deviation=1.0,
        noise_standard_deviation=0.1,
        optimize_hyperparameters=False,
        kernel_candidates=None,
        basis_candidates=None,
    ).fit(x, np.column_stack((x[:, 0], 1e150 * x[:, 0])))


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "acquisition-wrapper"])
@pytest.mark.parametrize(
    "make_model",
    [overflowing_second_output_gp, FirstOutputOnlyModel],
    ids=["predict-mean", "predict-selected"],
)
def test_boundary_plot_predicts_only_the_plotted_output(
    make_model: Callable[[], GaussianProcessSurrogate | FirstOutputOnlyModel], wrapped: bool
) -> None:
    """A boundary plot predicts only the plotted output, also through ``AcquisitionModel``."""
    model = make_model()
    plotted = AcquisitionModel(model) if wrapped else model
    artists = plot_surrogate_boundary(
        Figure().subplots(),
        plotted,
        5e159,
        domain_bounds=np.array([[0.0], [1e160]]),
        interpolation_points=5,
    )
    crossings = np.concatenate([_boundary_x(artist) for artist in artists])
    # Output 0 is the first coordinate, so the level 5e159 crosses at x = 5e159.
    assert_allclose(crossings, [5e159], rtol=1e-9)


@pytest.mark.parametrize("measure_index", [-1, 2])
@pytest.mark.parametrize("mean_capability", [True, False], ids=["predict-mean", "predict"])
def test_boundary_plot_rejects_negative_and_unavailable_output_indices(
    measure_index: int, mean_capability: bool
) -> None:
    """A negative or unavailable output index raises IndexError on both prediction routes."""
    x = np.linspace(0.0, 1.0, 6)[:, None]
    y = np.column_stack((x[:, 0], x[:, 0] ** 2))
    model = (
        GaussianProcessSurrogate(
            length_scale=0.5,
            optimize_hyperparameters=False,
            kernel_candidates=None,
            basis_candidates=None,
        ).fit(x, y)
        if mean_capability
        else PolynomialSurrogate(2).fit(x, y)
    )
    with pytest.raises(IndexError, match="unavailable output"):
        plot_surrogate_boundary(
            Figure().subplots(), model, 0.5, measure_index=measure_index, interpolation_points=5
        )


def test_more_than_three_free_dimensions_are_rejected() -> None:
    """More than three free coordinates are rejected."""
    model = CoordinateSumModel(np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))
    axes = plt.figure().add_subplot(projection="3d")
    with pytest.raises(ValueError, match="one, two, or three design variables must remain free"):
        plot_surrogate_boundary(axes, model, 1.5, interpolation_points=3)


def test_boundary_failure_preserves_existing_artists_on_borrowed_axes() -> None:
    """A failed boundary draw keeps the caller's existing artists on borrowed axes."""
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
    assert_allclose(np.asarray(sentinel.get_ydata()), [1.0, 0.0], atol=1e-12)


def test_classifier_two_dimensional_contour_lies_on_the_affine_level() -> None:
    """The classifier contour of the score x lies exactly at the level x = 0.25."""

    @dataclass
    class FirstCoordinateScore:
        """Use the first coordinate as the score over stored sample-major design_samples."""

        design_samples: FloatArray

        def decision_function(self, designs: FloatArray) -> FloatArray:
            """Return the first coordinate as the signed score."""
            return designs[:, 0]

    figure = Figure()
    FigureCanvasAgg(figure)
    field = FirstCoordinateScore(np.array([[0.0, 0.0], [1.0, 1.0]]))
    contour = plot_classifier_decision_boundary_2d(
        figure.subplots(), field, field.design_samples, resolution=3, level=0.25
    )
    assert contour
    assert isinstance(contour[0], QuadContourSet)
    segments = contour[0].allsegs[0]
    assert segments
    assert_allclose(np.concatenate(segments)[:, 0], 0.25, atol=1e-12)


def test_two_dimensional_classifier_boundary_returns_configured_artists() -> None:
    """A styled two-dimensional classifier contour stays on the line x + y = 1."""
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
    for artist in artists:
        assert isinstance(artist, Collection)
        vertices = np.concatenate([path.vertices for path in artist.get_paths()])
        assert np.ptp(vertices[:, 0]) > 0.9
        assert_allclose(vertices.sum(axis=1), 1.0, atol=1e-10)
        assert_allclose(np.asarray(artist.get_edgecolor()), [[0.2, 0.4, 0.6, 1.0]], atol=1e-12)
        assert_allclose(np.asarray(artist.get_linewidth()), 2.0, atol=1e-12)


def test_three_dimensional_classifier_boundary_returns_surface_collection() -> None:
    """A styled three-dimensional classifier surface keeps its sum plane on borrowed axes."""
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
    """Translation, scaling, and tiny scores do not move affine planes or add false crossings."""
    samples = origin + scale * np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    # The zero score lies at normalized x = 0.5. With tiny scores, products of
    # same-sign corner scores underflow and must not create extra crossings.
    corners = origin + scale * np.array(
        [[0.5, 0.0, 0.0], [0.5, 0.0, 1.0], [0.5, 1.0, 0.0], [0.5, 1.0, 1.0]]
    )

    class Plane:
        """Expose the analytic score for the normalized x = 0.5 plane."""

        def decision_function(self, points: np.ndarray) -> np.ndarray:
            """Return the scaled signed distance from the normalized plane x = 0.5."""
            return score_scale * ((points[:, 0] - origin) / scale - 0.5)

    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    surface = plot_classifier_decision_boundary_3d(axis, Plane(), samples, resolution=4)
    assert surface.axes is axis
    assert_surface_projects_to_polygon(surface, corners)


def test_bad_score_shape_is_rejected() -> None:
    """A classifier score with one row too few is rejected."""

    class BadClassifier:
        """Return one fewer score row than requested to test classifier-grid validation."""

        def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
            """Return one score row fewer than requested."""
            return np.ones((design_samples.shape[0] - 1, 1))

    _, axes = plt.subplots()
    with pytest.raises(ValueError, match="one row per design sample"):
        plot_classifier_decision_boundary_2d(
            axes, BadClassifier(), [[0.0, 0.0], [1.0, 1.0]], resolution=5
        )


def draw_batched_boundary(case: str, batch_size: int | None) -> tuple[list[int], np.ndarray]:
    """Draw one batching case on new axes; return the call row counts and the drawn vertices.

    Parameters
    ----------
    case : str
        "level set" (5 x 5 grid), "classifier 2d" (5 x 5 grid), or "classifier 3d" (3 x 3 x 3).
    batch_size : int | None
        ``prediction_batch_size`` of the plot call.
    """
    unit = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    if case == "classifier 3d":
        figure = plt.figure()
        axes_3d = figure.add_subplot(projection="3d")
        classifier = RowCountingPlanarClassifier()
        surface = plot_classifier_decision_boundary_3d(
            axes_3d, classifier, unit, resolution=3, prediction_batch_size=batch_size
        )
        figure.canvas.draw()
        paths, calls = surface.get_paths(), classifier.calls
    else:
        figure, axes = plt.subplots()
        if case == "level set":
            model = RowCountingSumModel(unit[:, :2])
            artists = plot_surrogate_boundary(
                axes, model, 1.0, interpolation_points=5, prediction_batch_size=batch_size
            )
            calls = model.calls
        else:
            planar = RowCountingPlanarClassifier()
            artists = plot_classifier_decision_boundary_2d(
                axes, planar, unit[:, :2], resolution=5, prediction_batch_size=batch_size
            )
            calls = planar.calls
        assert isinstance(artists[0], QuadContourSet)
        paths = artists[0].get_paths()
    plt.close(figure)
    return calls, np.concatenate([path.vertices for path in paths])


# The grids hold 25, 25, and 27 designs; n designs split into ceil(n / b) consecutive batches.
# These batch counts are also cases of G151-prediction-batches.json.
@pytest.mark.parametrize(
    "case,batch_size,expected",
    [
        ("level set", 10, [10, 10, 5]),
        ("classifier 2d", 7, [7, 7, 7, 4]),
        ("classifier 3d", 10, [10, 10, 7]),
    ],
)
def test_boundary_plots_predict_in_bounded_batches(
    case: str, batch_size: int, expected: list[int]
) -> None:
    """Boundary plots predict the grid in bounded batches, in order, with unchanged geometry."""
    calls, vertices = draw_batched_boundary(case, batch_size)
    assert calls == expected
    whole_calls, whole_vertices = draw_batched_boundary(case, None)
    assert whole_calls == [sum(expected)]
    # Both fixtures compute each row on its own, so batching must not change the geometry.
    assert_allclose(vertices, whole_vertices, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("value,error", [(0, ValueError), (True, TypeError), (2.5, TypeError)])
def test_boundary_batch_size_is_validated(value: float, error: type[Exception]) -> None:
    """An invalid ``prediction_batch_size`` raises before any model or classifier call."""
    unit = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    model = RowCountingSumModel(unit[:, :2])
    classifier = RowCountingPlanarClassifier()
    _, axes = plt.subplots()
    axes_3d = plt.figure().add_subplot(projection="3d")
    # Pass a fractional size unchanged to test rejection by each public entry point.
    with pytest.raises(error, match="prediction_batch_size"):
        plot_surrogate_boundary(
            axes,
            model,
            1.0,
            prediction_batch_size=value,  # type: ignore[arg-type]
        )
    with pytest.raises(error, match="prediction_batch_size"):
        plot_classifier_decision_boundary_2d(
            axes,
            classifier,
            unit[:, :2],
            prediction_batch_size=value,  # type: ignore[arg-type]
        )
    with pytest.raises(error, match="prediction_batch_size"):
        plot_classifier_decision_boundary_3d(
            axes_3d,
            classifier,
            unit,
            prediction_batch_size=value,  # type: ignore[arg-type]
        )
    assert model.calls == []
    assert classifier.calls == []


def test_real_classifier_training_composes_with_boundary_plotting() -> None:
    """A fitted linear classifier draws its separating line at x = 0.5 and its support vectors."""
    # The first scikit-learn import sets OpenMP defaults and consumes Python random state.
    # Restore them before training so the state guard still checks the model and plot.
    missing = [key for key in ("KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK") if key not in os.environ]
    stream = random.getstate()
    try:
        import_module("sklearn.svm")
    finally:
        random.setstate(stream)
        for key in missing:
            os.environ.pop(key, None)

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
    paths: list[Path] = []
    for handle in handles:
        assert isinstance(handle, Collection)
        paths.extend(handle.get_paths())
    vertices = np.concatenate([path.vertices for path in paths])
    assert vertices.size
    # The symmetric data place the linear support-vector machine (SVM) boundary halfway.
    assert_allclose(vertices[:, 0], 0.5, atol=1e-10)
    assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-10)
    assert classifier.support_vectors_.shape[1] == 2
    assert classifier.support_vectors_.size
    assert all(tuple(row) in {tuple(x) for x in samples} for row in classifier.support_vectors_)


def test_training_points_and_support_vectors_plot_in_two_and_three_dimensions() -> None:
    """Training plots keep true labels, false labels, and support vectors apart in 2-D and 3-D."""
    samples_2d = np.array([[0.0, 0.0], [1.0, 1.0], [0.4, 0.6]])
    labels = np.array([False, True, True])
    _, axes_2d = plt.subplots()
    artists_2d = plot_classifier_training_data_2d(
        axes_2d, PlanarClassifier(), samples_2d, labels, support_vectors=samples_2d[[2]]
    )
    for artist, expected in zip(
        artists_2d, ([[1.0, 1.0], [0.4, 0.6]], [[0.0, 0.0]], [[0.4, 0.6]]), strict=True
    ):
        assert isinstance(artist, Line2D)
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
        assert isinstance(artist, Line3D)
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
    assert isinstance(true_artist, Line2D)
    assert isinstance(false_artist, Line2D)
    assert isinstance(support_artist, Line2D)
    assert_allclose(np.asarray(true_artist.get_xdata()), [1.0, 3.0])
    assert_allclose(np.asarray(false_artist.get_xdata()), [0.0])
    assert_allclose(np.asarray(support_artist.get_xdata()), [10.0, 12.0])
    assert_allclose(np.asarray(support_artist.get_ydata()), [20.0, 23.0])
    assert true_artist.get_marker() == "x"
    assert_allclose(np.asarray(true_artist.get_color()), [0.25, 0.5, 0.75])
    assert_allclose(support_artist.get_markersize(), 9, rtol=0.0, atol=1e-12)


# Cases of G152-positive-class.json: labels, positive class, accepted rows, rejected rows,
# and the legend texts of both groups. The samples are the rows of _GROUP_SAMPLES.
# The default positive class is True, the largest number, or the last text in code-point
# order. Numeric labels without rows select no class.
_GROUP_SAMPLES = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
_POSITIVE_CLASS_CASES = [
    (
        np.array([False, True, True]),
        None,
        [1, 2],
        "accepted (label: true)",
        "rejected (label: false)",
    ),
    (np.array([-1, 1, 1]), None, [1, 2], "accepted (label: 1)", "rejected (label: -1)"),
    (
        np.array(["bad", "good", "good"]),
        None,
        [1, 2],
        "accepted (label: good)",
        "rejected (label: bad)",
    ),
    (
        np.array(["bad", "good", "good"]),
        "bad",
        [0],
        "accepted (label: bad)",
        "rejected (label: good)",
    ),
    (np.array([0, 1, 2]), 1, [1], "accepted (label: 1)", "rejected (other labels)"),
    (
        np.array([False, True, True]),
        False,
        [0],
        "accepted (label: false)",
        "rejected (label: true)",
    ),
    (np.empty(0), None, [], "accepted (no label)", "rejected (no other label)"),
]


@pytest.mark.parametrize(
    "labels,positive_class,accepted_rows,accepted_label,rejected_label", _POSITIVE_CLASS_CASES
)
def test_positive_class_selects_the_accepted_group(
    labels: np.ndarray,
    positive_class: bool | int | str | None,
    accepted_rows: list[int],
    accepted_label: str,
    rejected_label: str,
) -> None:
    """The rows equal to the positive class form the accepted group, all others the rejected."""
    samples = _GROUP_SAMPLES[: labels.size]
    _, axes = plt.subplots()
    accepted, rejected, _ = plot_classifier_training_data_2d(
        axes,
        PlanarClassifier(),
        samples,
        labels,
        positive_class=positive_class,
        support_vectors=np.empty((0, 2)),
    )
    others = [row for row in range(labels.size) if row not in accepted_rows]
    for artist, rows, label in (
        (accepted, accepted_rows, accepted_label),
        (rejected, others, rejected_label),
    ):
        assert isinstance(artist, Line2D)
        assert_allclose(
            np.column_stack(artist.get_data()).reshape(-1, 2), samples[rows], atol=1e-12
        )
        assert artist.get_label() == f"{label} ({len(rows)})"


def test_positive_class_errors() -> None:
    """An absent class, a class of another kind, or a NaN label raises before drawing."""
    _, axes = plt.subplots()
    text = np.array(["bad", "good", "good"])
    with pytest.raises(ValueError, match="positive_class must equal one of the training labels"):
        plot_classifier_training_data_2d(
            axes, PlanarClassifier(), _GROUP_SAMPLES, text, positive_class="ugly"
        )
    with pytest.raises(TypeError, match="positive_class must have the type of the labels"):
        plot_classifier_training_data_2d(
            axes, PlanarClassifier(), _GROUP_SAMPLES, [-1, 1, 1], positive_class="1"
        )
    with pytest.raises(ValueError, match="labels must not contain NaN"):
        plot_classifier_training_data_2d(
            axes, PlanarClassifier(), _GROUP_SAMPLES, [0.0, np.nan, 1.0]
        )


@pytest.mark.parametrize("full_grid,panels", [(False, 6), (True, 9)])
def test_scatter_matrix_holds_one_axes_per_plotted_pair_and_column(
    full_grid: bool, panels: int
) -> None:
    """The matrix has 3 histograms plus 3 lower-triangle or 6 off-diagonal scatter axes."""
    figure = plot_data_scatter_full(
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        np.array([2.0, 3.0]),
        full_grid=full_grid,
    )
    assert len(figure.axes) == panels
    assert all(axis.has_data() for axis in figure.axes)


def test_scatter_matrix_keeps_two_or_three_ticks_on_a_narrow_range() -> None:
    """A measure from 250 to 290 gets two or three tick labels, so they do not run together."""
    x = np.linspace(0.0, 1.0, 20)[:, None]
    figure = plot_data_scatter_full(x, 250.0 + 40.0 * x[:, 0] ** 2)
    for axis in figure.axes:
        low, high = axis.get_xlim()
        shown = [tick for tick in axis.get_xticks() if low <= tick <= high]
        assert 2 <= len(shown) <= 3, shown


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
        """Collect the figure collections with the given group identifier."""
        return [a for axis in figure.axes for a in axis.collections if a.get_gid() == gid]

    data_artists = collections(scatter, "observations")
    assert data_artists
    for artist in data_artists:
        # In the lower scatter matrix, plot design horizontally and response vertically.
        assert_allclose(
            np.asanyarray(artist.get_offsets()), np.column_stack((x[:, 0], y[:, 0])), atol=1e-12
        )
    cv_artists = collections(validation_plot, "held-out")
    assert cv_artists
    for artist in cv_artists:
        assert_allclose(
            np.asanyarray(artist.get_offsets()), np.column_stack((y[:, 0], y[:, 0])), atol=1e-12
        )
    lines = [
        line
        for axis in sections.axes
        for line in axis.lines
        if line.get_gid() == "response-section"
    ]
    assert lines
    for line in lines:
        horizontal = np.asarray(line.get_xdata())
        assert np.ptp(horizontal) > 1.0
        assert_allclose(np.asarray(line.get_ydata()), 2.0 * horizontal + 3.0, atol=1e-12)


def test_section_plot_renders_analytic_output_values() -> None:
    """The third output's section through the box center is 3 * (x + 0.5)."""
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
        np.allclose(line.get_ydata(), 3.0 * (np.asarray(line.get_xdata()) + 0.5), atol=1e-10)
        and np.ptp(np.asarray(line.get_xdata())) > 0.5
        for line in lines
    )


# The band full width is 4 * deviation: 20 % of the axis range for 1e307, 0.2 % for 1e305.
@pytest.mark.parametrize(("deviation", "narrow"), [(1e307, False), (1e305, True)])
def test_section_band_note_holds_when_the_axis_span_overflows(
    deviation: float, narrow: bool
) -> None:
    """The narrow-band note follows the band width when the axis span overflows to infinity."""

    class WideRange(_PlotSnapshot):
        """Predict a zero mean and a constant deviation for the measures -1e308 and 1e308."""

        design_samples = np.array([[0.0], [1.0]])
        # The axis ends are finite, but their difference overflows to infinity.
        measures = np.array([[-1e308], [1e308]])

        def predict(self, designs: FloatArray) -> Prediction:
            """Return a zero mean and the constant standard deviation of the case."""
            rows = np.asarray(designs).shape[0]
            return Prediction(
                np.zeros((rows, 1)),
                np.full((rows, 1), deviation),
                uncertainty_kind="response",
            )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Matplotlib autoscaling also overflows on this span. Filters added later take
        # precedence over the error filter above.
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"matplotlib\.")
        figure = plot_surrogate_sections(WideRange(), interpolation_points=5)
    # Do not draw the figure: the tick locator cannot place ticks on an overflowing span.
    axis = figure.axes[0]
    low, high = axis.get_ylim()
    assert np.isfinite([low, high]).all()
    assert ("narrower than 2 %" in axis.get_title()) is narrow
    edges = np.asarray(axis.collections[0].get_edgecolor())
    assert (edges.size > 0 and bool(np.all(edges[:, 3] > 0.0))) is not narrow


def test_failed_section_predictions_do_not_leak_figures() -> None:
    """A failed section prediction closes the figures that the plotting function created."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    class Broken(_PlotSnapshot):
        """Expose stored training arrays but fail every prediction to test error propagation."""

        design_samples = model.design_samples
        measures = model.measures

        def predict(self, designs: np.ndarray) -> Never:
            """Raise ValueError to simulate a prediction failure."""
            raise ValueError("prediction failure")

    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="prediction"):
        plot_surrogate_sections(Broken())
    assert set(plt.get_fignums()) == before


def test_two_dimensional_progress_draws_both_limit_contours() -> None:
    """Two-dimensional progress draws the limits 0.5 and 1.5 as the contours x + y = 0.5 and 1.5."""
    contours = contours_of(
        plot_top_down_iteration_progress(single_iteration_result(2), interpolation_points=8)
    )
    for level in (0.5, 1.5):
        selected = [contour for contour in contours if np.allclose(tuple(contour.levels), [level])]
        assert selected
        for contour in selected:
            assert_sum_contour(contour, level)


@pytest.mark.parametrize("domain", ["training", "design_space"])
def test_progress_snapshot_without_training_designs_is_rejected(domain: str) -> None:
    """A snapshot without training designs raises ValueError before any figure opens."""
    result = single_iteration_result(2)
    # This snapshot has no training range and no training markers to draw.
    empty = CoordinateSumModel(np.empty((0, 2)))
    snapshot = replace(result.iterations[0], model_before_update=empty)
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="progress snapshots must hold at least one training"):
        plot_top_down_iteration_progress(
            replace(result, iterations=(snapshot,)), plot_domain=domain, interpolation_points=5
        )
    assert set(plt.get_fignums()) == before


def test_three_dimensional_progress_draws_both_limit_boundaries() -> None:
    """Three-dimensional progress draws lower and upper limit isosurfaces with their own styles."""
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


def test_three_dimensional_progress_scene_is_not_cut_at_the_axes_rectangle() -> None:
    """The enlarged progress cube draws its lines, surfaces, and markers without clipping."""
    (figure,) = plot_top_down_iteration_progress(single_iteration_result(3), isosurface_points=6)
    try:
        axis = figure.axes[0]
        scene = [*axis.lines, *axis.collections]
        assert scene
        assert not any(artist.get_clip_on() for artist in scene)
    finally:
        plt.close(figure)


def test_two_dimensional_progress_plot_renders_multi_output_histories() -> None:
    """Each output keeps its own limits: 0.8 and 2.5 on 2s become the sums 0.4 and 1.25."""
    contours = contours_of(
        plot_top_down_iteration_progress(
            multi_output_result(2), interpolation_points=6, isosurface_points=5
        )
    )
    for response_level, coordinate_sum in ((0.5, 0.5), (1.5, 1.5), (0.8, 0.4), (2.5, 1.25)):
        selected = [c for c in contours if np.allclose(tuple(c.levels), [response_level])]
        assert selected
        for contour in selected:
            assert_sum_contour(contour, coordinate_sum)


def test_three_dimensional_progress_plot_renders_multi_output_histories() -> None:
    """Each three-dimensional response figure pairs one output's limits, for both outputs."""
    # One retained snapshot gives one figure per output and keeps the isosurface work small.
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


def test_progress_plot_draws_only_the_selected_measures_and_iterations() -> None:
    """Progress selections draw only the chosen measures and iterations, in record order."""
    # The default draws six figures: two outputs times three snapshot rounds.
    result = multi_output_result(2)
    figures = plot_top_down_iteration_progress(
        result, interpolation_points=4, measure_indices=[1], iterations=[3, 1]
    )
    titles = [figure.legends[0].get_title().get_text().split(",")[0] for figure in figures]
    # The figure order follows the records, not the order of the selection.
    assert titles == ["Round 1: $f_{2}$", "Round 3: $f_{2}$"]
    # An iteration that no record holds is an input error, not an empty selection.
    with pytest.raises(ValueError, match="iterations"):
        plot_top_down_iteration_progress(result, interpolation_points=4, iterations=[4])
    with pytest.raises(ValueError, match="measure_indices"):
        plot_top_down_iteration_progress(result, interpolation_points=4, measure_indices=[2])


def test_isosurface_points_are_validated() -> None:
    """A degenerate isosurface grid is rejected before any prediction."""
    predicted_rows: list[int] = []

    class CountingSumModel(CoordinateSumModel):
        """Record the number of designs of each prediction call."""

        def predict(self, design_samples: FloatArray) -> Prediction:
            """Record the call and return the coordinate sum."""
            predicted_rows.append(len(design_samples))
            return CoordinateSumModel.predict(self, design_samples)

    fixture = single_iteration_result(3)
    model = CountingSumModel(fixture.design_samples)
    result = replace(
        fixture,
        model=model,
        iterations=tuple(
            replace(iteration, model_before_update=model) for iteration in fixture.iterations
        ),
    )
    with pytest.raises(ValueError, match="isosurface_points must be an integer of at least two"):
        plot_top_down_iteration_progress(result, isosurface_points=1)
    assert predicted_rows == []


@pytest.mark.parametrize(
    "domain,expected", [("training", [0.2, 0.8]), ("design_space", [0.0, 1.0])]
)
def test_two_dimensional_progress_contour_uses_the_explicit_plot_domain(
    domain: str, expected: list[float]
) -> None:
    """The progress contour extent follows the training bounds or the full box, as requested."""
    result = train_top_down(
        LinearSurrogate,
        lambda x: x[:, :1],
        np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]]),
        Box(np.zeros(2), np.ones(2)),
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


def test_progress_tick_labels_keep_math_text_after_the_final_layout() -> None:
    """Negative tick labels stay math text after layout calls outside the style context."""
    result = train_top_down(
        LinearSurrogate,
        lambda x: x[:, :1],
        np.array([[-0.8, -0.8], [0.8, -0.8], [-0.8, 0.8], [0.8, 0.8]]),
        Box(-np.ones(2), np.ones(2)),
        lower_limits=np.array([-0.5]),
        upper_limits=np.array([0.5]),
        iterations=1,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS),
        limit_strategy=lambda request: CandidateSelection(np.array([[0.1, 0.1]]), np.array([0.0])),
    )
    figure = plot_top_down_iteration_progress(result, interpolation_points=5)[0]
    with warnings.catch_warnings():
        # The text font cmr10 has no minus glyph; a plain-text negative label warns.
        warnings.filterwarnings("error", message=".*[Gg]lyph.*")
        figure.draw_without_rendering()
    axis = figure.axes[0]
    labels = [label.get_text() for label in axis.get_xticklabels() + axis.get_yticklabels()]
    negative = [label for label in labels if "\N{MINUS SIGN}" in label or "-" in label]
    assert negative
    assert all(label.startswith("$") for label in negative)


def test_top_down_progress_plot_renders_model_boundaries_and_sample_sets() -> None:
    """A retained first-coordinate model shows vertical limits and distinct sample sets."""

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Select the midpoint (0.5, 0.5) with a unit acquisition score."""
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
            assert_allclose(np.asanyarray(artist.get_offsets()), expected, atol=1e-12)
        contours = [
            item for item in collections if isinstance(item, QuadContourSet) and not item.filled
        ]
        for limit in (0.25, 0.75):
            contour = next(item for item in contours if np.isclose(next(iter(item.levels)), limit))
            vertices = np.vstack([path.vertices for path in contour.get_paths()])
            assert vertices.shape[0] > 0
            assert_allclose(vertices[:, 0], limit, atol=1e-12)
            assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-12)


def gid_offsets(figure: Figure, gid: str) -> np.ndarray:
    """Return the offsets of the first scatter in the figure with the given group identifier."""
    collections = [item for axis in figure.axes for item in axis.collections]
    return np.asarray(next(item for item in collections if item.get_gid() == gid).get_offsets())


def progress_record(
    iteration: int,
    selected: list[list[float]],
    model: CoordinateSumModel | None,
) -> TopDownIteration:
    """Build one learning record on the unit square; a model of None means no snapshot."""
    designs = np.asarray(selected, dtype=float).reshape(-1, 2)
    return TopDownIteration(
        iteration=iteration,
        mode=CandidateMode.LIMIT,
        selected_designs=designs,
        selected_measures=np.sum(designs, axis=1, keepdims=True),
        acquisition=np.zeros(designs.shape[0]),
        candidate_selections=(),
        model_before_update=model,
    )


def unit_square_history(
    records: tuple[TopDownIteration, ...], final_checkpoint: TopDownIteration | None = None
) -> TopDownActiveLearningResult:
    """Build a unit-square result with initial designs (0, 0), (1, 1) and limits 0.5, 1.5."""
    initial = np.array([[0.0, 0.0], [1.0, 1.0]])
    return TopDownActiveLearningResult(
        model=CoordinateSumModel(initial),
        design_samples=initial,
        measures=np.sum(initial, axis=1, keepdims=True),
        lower_limits=np.array([0.5]),
        upper_limits=np.array([1.5]),
        initial_rng_state={},
        iterations=records,
        design_space=Box(np.zeros(2), np.ones(2)),
        initial_designs=initial,
        final_checkpoint=final_checkpoint,
    )


def test_progress_plot_without_snapshots_warns_and_shows_observed_designs() -> None:
    """A run without snapshots warns once and draws an observation-only figure."""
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
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY),
    )
    assert result.iterations[0].model_before_update is None
    with pytest.warns(MissingModelSnapshotWarning, match=r"iterations \[1\]"):
        (figure,) = plot_top_down_iteration_progress(
            result,
            interpolation_points=8,
            training_options={"gid": "observed"},
            evaluated_options={"gid": "selected"},
        )
    assert not contours_of([figure])
    assert "model snapshot unavailable" in figure.legends[0].get_title().get_text()
    # The observed designs are the ones measured before the round: the initial designs.
    assert result.initial_designs is not None
    assert_allclose(gid_offsets(figure, "observed"), result.initial_designs, atol=1e-12)
    assert_allclose(gid_offsets(figure, "observed"), [[0.0, 0.0], [1.0, 1.0]], atol=1e-12)
    assert_allclose(gid_offsets(figure, "selected"), [[0.5, 0.5]], atol=1e-12)


def test_progress_plot_default_selection_and_final_checkpoint() -> None:
    """The default draws rounds with designs or a snapshot and reads the final checkpoint."""
    initial = np.array([[0.0, 0.0], [1.0, 1.0]])
    model = CoordinateSumModel(initial)
    second = progress_record(2, [[0.75, 0.5]], None)
    # Iteration 1 has a snapshot and a design, 2 only a design, and 3 neither,
    # so the default draws iterations 1 and 2.
    records = (
        progress_record(1, [[0.25, 0.5]], model),
        second,
        progress_record(3, [], None),
    )
    with pytest.warns(MissingModelSnapshotWarning, match=r"iterations \[2\]"):
        figures = plot_top_down_iteration_progress(
            unit_square_history(records),
            training_options={"gid": "observed"},
            interpolation_points=5,
        )
    titles = [figure.legends[0].get_title().get_text().split(",")[0] for figure in figures]
    assert titles == ["Round 1: $f_{1}$", "Round 2: $f_{1}$"]
    assert contours_of(figures[:1])
    assert not contours_of(figures[1:])
    assert "model snapshot unavailable" in figures[1].legends[0].get_title().get_text()
    # Iteration 2 observes the initial designs and the design selected in iteration 1.
    assert_allclose(
        gid_offsets(figures[1], "observed"), [[0.0, 0.0], [1.0, 1.0], [0.25, 0.5]], atol=1e-12
    )
    # A sparse policy with retain_final=True keeps this snapshot in final_checkpoint.
    checkpoint = replace(second, model_before_update=model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingModelSnapshotWarning)
        checkpointed = plot_top_down_iteration_progress(
            unit_square_history(records, final_checkpoint=checkpoint),
            training_options={"gid": "observed"},
            interpolation_points=5,
        )
    assert len(checkpointed) == 2
    assert all(contours_of([figure]) for figure in checkpointed)
    with pytest.warns(MissingModelSnapshotWarning, match=r"iterations \[3\]"):
        (explicit,) = plot_top_down_iteration_progress(
            unit_square_history(records),
            iterations=[3],
            training_options={"gid": "observed"},
            interpolation_points=5,
        )
    assert "model snapshot unavailable" in explicit.legends[0].get_title().get_text()
    assert not contours_of([explicit])


def test_progress_plot_figure_budget_raises_before_drawing() -> None:
    """Exceeding ``maximum_figures`` raises before any figure or prediction."""
    model = RowCountingSumModel(np.array([[0.0, 0.0], [1.0, 1.0]]))
    # Both records share the counting model, so an early prediction shows in its calls.
    records = (progress_record(1, [[0.5, 0.5]], model), progress_record(2, [[0.25, 0.5]], model))
    before = plt.get_fignums()
    with pytest.raises(ValueError, match=r"maximum_figures \(1\)"):
        plot_top_down_iteration_progress(unit_square_history(records), maximum_figures=1)
    assert plt.get_fignums() == before
    assert model.calls == []


def test_progress_plot_applies_figure_options_and_prediction_batches() -> None:
    """The progress plot applies figure options and predicts in batches of 10, 10, and 5 rows."""
    model = RowCountingSumModel(np.array([[0.0, 0.0], [1.0, 1.0]]))
    result = unit_square_history((progress_record(1, [[0.5, 0.5]], model),))
    (figure,) = plot_top_down_iteration_progress(
        result, interpolation_points=5, prediction_batch_size=10, figure_options={"dpi": 72}
    )
    # The 25 map designs give these batches (also a case of G151-prediction-batches.json).
    assert model.calls == [10, 10, 5]
    assert figure.dpi == 72
    with pytest.raises(TypeError, match="figure_options"):
        # A sequence of pairs is not a mapping.
        plot_top_down_iteration_progress(
            result,
            figure_options=[("dpi", 72)],  # type: ignore[arg-type]
        )


def test_cross_validation_residual_panels_show_prediction_minus_observation() -> None:
    """Residual panels plot predicted minus observed, and ``max_columns=1`` keeps one column."""
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    # A line fitted to these curves leaves nonzero held-out errors. Positive outputs keep the
    # logarithmic error metrics defined.
    y = np.column_stack((x[:, 0] ** 2, x[:, 0] ** 3 + 2.0))
    validation = cross_validate(
        LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(0)
    )
    figure = plot_cross_validation_predictions(validation, show_residuals=True, max_columns=1)
    try:
        # With max_columns=1, each comparison panel is followed by its residual panel.
        assert len(figure.axes) == 4
        for index in range(2):
            residual_axis = figure.axes[2 * index + 1]
            (points,) = residual_axis.collections
            truth = np.asarray(validation.true_measures)[:, index]
            error = np.asarray(validation.predictions)[:, index] - truth
            assert_allclose(
                np.asanyarray(points.get_offsets()), np.column_stack((truth, error)), atol=1e-12
            )
            low, high = residual_axis.get_ylim()
            assert low == pytest.approx(-high)
        figure.canvas.draw()
        lefts = {round(axis.get_position().x0, 6) for axis in figure.axes}
        assert len(lefts) == 1
    finally:
        plt.close(figure)


def test_cross_validation_grid_keeps_readable_panels_when_rows_exceed_the_height_cap() -> None:
    """Six measures in per-fold rows with residuals keep panels at least 0.7 inch high."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = np.column_stack([(index + 1.0) * x[:, 0] + 7.0 for index in range(6)])
    result = cross_validate(LinearSurrogate, x, y, data_validation_partition=3, rng=0)
    figure = plot_cross_validation_predictions(result, panels="per-fold", show_residuals=True)
    try:
        figure.canvas.draw()
        heights = [axis.get_position().height * figure.get_figheight() for axis in figure.axes]
        assert min(heights) >= 0.7
    finally:
        plt.close(figure)


def affine_cross_validation() -> CrossValidationResult:
    """Cross-validate a line on y = 2x + 3 at nine points with three folds."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = 2.0 * x[:, 0] + 3.0
    return cross_validate(LinearSurrogate, x, y, data_validation_partition=3, rng=0)


def test_per_fold_panels_show_each_fold_with_its_metrics() -> None:
    """Each per-fold panel shows only its fold's held-out rows and that fold's metrics."""
    result = affine_cross_validation()
    figure = plot_cross_validation_predictions(
        result, panels="per-fold", scatter_options={"gid": "held-out"}
    )
    assert len(figure.axes) == 3
    fold_index = np.asarray(result.fold_index)
    for fold, axis in enumerate(figure.axes):
        # Compare with the result arrays, so the check does not depend on the fit.
        mask = fold_index == fold
        (points,) = [item for item in axis.collections if item.get_gid() == "held-out"]
        expected = np.column_stack(
            (np.asarray(result.true_measures)[mask, 0], np.asarray(result.predictions)[mask, 0])
        )
        assert_allclose(np.asanyarray(points.get_offsets()), expected, atol=1e-12)
        assert axis.get_title().startswith(f"fold {fold + 1}:")
        assert axis.get_xlim() == figure.axes[0].get_xlim()
        assert axis.get_ylim() == figure.axes[0].get_ylim()
    # A NaN coefficient of determination in fold 2 must show only in the second title.
    second = replace(result.fold_metrics[1], r_squared=np.array([np.nan]))
    changed = replace(result, fold_metrics=(result.fold_metrics[0], second, result.fold_metrics[2]))
    titles = [
        axis.get_title()
        for axis in plot_cross_validation_predictions(changed, panels="per-fold").axes
    ]
    assert ["unavailable" in title for title in titles] == [False, True, False]


def test_per_fold_panels_reject_missing_fold_metrics() -> None:
    """Per-fold titles need fold metrics, and an unknown layout name is rejected."""
    result = replace(affine_cross_validation(), fold_metrics=())
    with pytest.raises(ValueError, match="one record per fold"):
        plot_cross_validation_predictions(result, panels="per-fold")
    # Without metric titles, the same result draws one panel per fold.
    figure = plot_cross_validation_predictions(result, panels="per-fold", show_metrics=False)
    assert [axis.get_title() for axis in figure.axes] == ["fold 1", "fold 2", "fold 3"]
    # Layout names follow the choice-name rule, so the near miss "perfold" names no layout.
    with pytest.raises(ValueError, match="panels must be one of 'pooled', 'per-fold'"):
        plot_cross_validation_predictions(result, panels="perfold")  # type: ignore[arg-type]


def test_section_selection_draws_only_the_selected_pairs() -> None:
    """Section selections draw only the selected pairs, in column order."""
    x = np.random.default_rng(1).uniform(-1.0, 1.0, (20, 3))
    model = LinearSurrogate().fit(x, np.column_stack((x[:, 0], x @ [1.0, 2.0, 3.0])))
    figure = plot_surrogate_sections(model, variable_indices=[2, 0], measure_indices=[1])
    try:
        # The panel order follows the columns, not the order of the selection.
        assert [axis.get_xlabel() for axis in figure.axes] == ["$x_{1}$", "$x_{3}$"]
        assert figure.axes[0].get_ylabel() == "$f_{2}$"
        for axis, slope in zip(figure.axes, (1.0, 3.0), strict=True):
            line = axis.lines[0]
            assert_allclose(
                np.ptp(np.asarray(line.get_ydata())) / np.ptp(np.asarray(line.get_xdata())), slope
            )
    finally:
        plt.close(figure)
    with pytest.raises(ValueError, match="variable_indices"):
        plot_surrogate_sections(model, variable_indices=[3])


def test_three_dimensional_slices_show_the_limits_at_each_slice_height() -> None:
    """Three-dimensional slices locate x1 + x2 = limit - x3 and put designs in the right slab."""
    (figure,) = plot_top_down_iteration_progress(
        single_iteration_result(3),
        interpolation_points=9,
        slices=2,
        training_options={"gid": "training"},
    )
    try:
        maps = figure.axes
        assert len(maps) == 2
        for axis, height in zip(maps, (0.25, 0.75), strict=True):
            contours = [
                item
                for item in axis.collections
                if isinstance(item, QuadContourSet) and not item.filled
            ]
            levels = sorted(float(next(iter(item.levels))) for item in contours)
            assert levels == [level for level in (0.5, 1.5) if 0.0 <= level - height <= 2.0]
            for contour in contours:
                assert_sum_contour(contour, float(next(iter(contour.levels))) - height)
        # Two slabs split x3 at 0.5. The design (1, 1, 1) on the upper box face is in the last slab.
        offsets = [
            next(item for item in axis.collections if item.get_gid() == "training").get_offsets()
            for axis in maps
        ]
        assert_allclose(np.asanyarray(offsets[0]), [[0.0, 0.0]])
        assert_allclose(np.asanyarray(offsets[1]), [[1.0, 1.0]])
    finally:
        plt.close(figure)


@dataclass(slots=True)
class ShiftedSumModel(_PlotSnapshot):
    """Predict the coordinate sum plus a shift as output 1 and twice the sum as output 2."""

    design_samples: FloatArray
    shift: float = 0.25

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the shifted sum and the doubled sum of every queried design."""
        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        return Prediction(np.column_stack((total + self.shift, 2.0 * total)))


def test_learning_history_measures_the_changed_share_against_the_final_model() -> None:
    """The learning history measures the changed share against the final model per output."""
    result = multi_output_result(2)
    result = replace(result, model=ShiftedSumModel(result.design_samples))
    figure = plot_top_down_learning_history(result, evaluation_points=20_000)
    try:
        share_axis, count_axis = figure.axes
        first, second = share_axis.lines[:2]
        # Output 1 changes class where the sum s is in [0.25, 0.5) or (1.25, 1.5]: areas 0.09375
        # and 0.15625. The 20 000 Monte Carlo points give a standard error below 0.3 points.
        assert_allclose(np.asarray(first.get_ydata()), 25.0, atol=1.5)
        assert_allclose(np.asarray(second.get_ydata()), 0.0)
        # Each round evaluated one design.
        heights = []
        for patch in count_axis.patches:
            assert isinstance(patch, Rectangle)
            if patch.get_height() > 0:
                heights.append(patch.get_height())
        assert heights == [1.0, 1.0, 1.0]
    finally:
        plt.close(figure)


@dataclass(slots=True)
class SecondCoordinateModel(_PlotSnapshot):
    """Predict the second design coordinate as the single measure."""

    design_samples: FloatArray

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the second coordinate of every queried design."""
        return Prediction(np.asarray(design_samples, dtype=float)[:, 1:2])


def test_three_dimensional_markers_behind_the_shaded_surface_are_tinted() -> None:
    """Only the training design behind the shaded plane x2 = 0.5 is tinted."""
    # The default camera (elevation 24, azimuth -55 degrees) is on the side of small x2,
    # so the plane x2 = 0.5 hides (0.5, 0.9, 0.5) and not (0.5, 0.1, 0.5).
    train = np.array([[0.5, 0.1, 0.5], [0.5, 0.9, 0.5]])
    model = SecondCoordinateModel(train)
    record = TopDownIteration(
        iteration=1,
        mode=CandidateMode.LIMIT,
        selected_designs=np.empty((0, 3)),
        selected_measures=np.empty((0, 1)),
        acquisition=np.empty(0),
        candidate_selections=(),
        model_before_update=model,
    )
    result = TopDownActiveLearningResult(
        model=model,
        design_samples=train,
        measures=train[:, 1:2],
        lower_limits=np.array([0.5]),
        upper_limits=np.array([np.inf]),
        initial_rng_state={},
        iterations=(record,),
        design_space=Box(np.zeros(3), np.ones(3)),
    )
    (figure,) = plot_top_down_iteration_progress(
        result, isosurface_points=5, plot_domain="design_space", training_options={"gid": "t"}
    )
    try:
        points, *redrawn = [item for item in figure.axes[0].collections if item.get_gid() == "t"]
        figure.canvas.draw()
        # The training artist keeps both designs; the hidden one is transparent there. A
        # drawn three-dimensional scatter lists its colors in depth order, so the check
        # counts the visible marks instead of indexing them.
        edges = np.asarray(points.get_edgecolor())
        assert edges.shape[0] == 2
        assert np.count_nonzero(edges[:, 3] > 0.0) == 1
        assert_allclose(edges[edges[:, 3] > 0.0, :3], [to_rgb("#5a5a5a")])
        # One more artist draws the hidden design as a dimmed mark.
        (receding,) = redrawn
        assert_allclose(np.asarray(receding.get_offsets()).shape[0], 1)
        assert not np.allclose(np.asarray(receding.get_edgecolor())[0, :3], to_rgb("#5a5a5a"))
        labels = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        assert any("behind the solid surface" in label for label in labels)
    finally:
        plt.close(figure)


def test_three_dimensional_depth_cue_handles_two_opaque_surfaces_and_per_mark_sizes() -> None:
    """Two opaque limit surfaces and per-mark sizes draw each hidden design once."""
    train = np.array([[0.5, 0.1, 0.5], [0.5, 0.9, 0.5]])
    model = SecondCoordinateModel(train)
    # The surfaces x2 = 0.3 and x2 = 0.6 both hide the first design and neither hides the second.
    selected = np.array([[0.5, 0.9, 0.5], [0.5, 0.1, 0.5]])
    record = TopDownIteration(
        iteration=1,
        mode=CandidateMode.LIMIT,
        selected_designs=selected,
        selected_measures=selected[:, 1:2],
        acquisition=np.zeros(2),
        candidate_selections=(),
        model_before_update=model,
    )
    result = TopDownActiveLearningResult(
        model=model,
        design_samples=train,
        measures=train[:, 1:2],
        lower_limits=np.array([0.3]),
        upper_limits=np.array([0.6]),
        initial_rng_state={},
        iterations=(record,),
        design_space=Box(np.zeros(3), np.ones(3)),
    )
    (figure,) = plot_top_down_iteration_progress(
        result,
        isosurface_points=5,
        plot_domain="design_space",
        upper_boundary_options={"alpha": 0.4},
        evaluated_options={"s": np.array([40.0, 60.0]), "gid": "selected"},
    )
    try:
        figure.canvas.draw()
        sizes: list[float] = []
        for item in figure.axes[0].collections:
            if item.get_gid() == "selected":
                assert isinstance(item, PathCollection)
                sizes.extend(float(size) for size in np.atleast_1d(item.get_sizes()))
        # The front design keeps 60, the hidden design keeps 40; each is drawn once.
        assert sorted(sizes) == [40.0, 60.0]
    finally:
        plt.close(figure)


def test_classifier_boundary_lies_under_training_marks_drawn_before_it() -> None:
    """The 2-D boundary lies under earlier training marks, and rejected crosses are outlined."""
    figure = Figure()
    axis = figure.subplots()
    samples = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    labels = np.array([False, False, False, True])
    marks = plot_classifier_training_data_2d(axis, PlanarClassifier(), samples, labels)
    contour = plot_classifier_decision_boundary_2d(
        axis, PlanarClassifier(), samples, resolution=11, show_predicted_sides=True
    )[0]
    assert contour.get_zorder() < min(mark.get_zorder() for mark in marks)
    accepted, rejected, _ = marks
    assert rejected.get_path_effects()
    assert not accepted.get_path_effects()


def test_classifier_predicted_sides_are_filled_and_named() -> None:
    """The accepted fill lies where x + y >= 1 and the hatched rejected fill below, both named."""
    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    samples = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    artists = plot_classifier_decision_boundary_2d(
        axis, PlanarClassifier(), samples, resolution=11, show_predicted_sides=True
    )
    limits = (axis.get_xlim(), axis.get_ylim())
    accepted, rejected, hatch_layer = artists[1], artists[2], artists[3]
    assert isinstance(accepted, QuadContourSet)
    assert isinstance(rejected, QuadContourSet)
    assert isinstance(hatch_layer, QuadContourSet)
    vertices = np.concatenate([path.vertices for path in accepted.get_paths()])
    # The planar score is x + y - 1, so the accepted side lies above the diagonal.
    assert np.all(vertices.sum(axis=1) >= 1.0 - 1e-9)
    # The rejected side is filled below the diagonal and carries the hatch.
    rejected_vertices = np.concatenate([path.vertices for path in rejected.get_paths()])
    assert rejected_vertices.size
    assert np.all(rejected_vertices.sum(axis=1) <= 1.0 + 1e-9)
    hatched = np.concatenate([path.vertices for path in hatch_layer.get_paths()])
    assert np.all(hatched.sum(axis=1) <= 1.0 + 1e-9)
    (hatch,) = hatch_layer.hatches
    assert hatch is not None and set(hatch) == {"/"}
    labels = axis.get_legend_handles_labels()[1]
    assert any(label.startswith("predicted accepted") for label in labels)
    assert any(label.startswith("predicted rejected") for label in labels)
    # The legend keys draw nothing and keep the axes limits.
    figure.legend()
    figure.canvas.draw()
    assert (axis.get_xlim(), axis.get_ylim()) == limits


def test_three_dimensional_classifier_keeps_the_caller_vertical_axis() -> None:
    """A caller camera with a vertical x2 axis keeps x2 vertical on the screen."""
    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    axis.view_init(elev=20.0, azim=-60.0, vertical_axis="y")
    samples = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    plot_classifier_decision_boundary_3d(axis, PlanarClassifier(), samples, resolution=5)
    x, y, _ = proj3d.proj_transform(
        np.array([0.5, 0.5]), np.array([0.2, 0.8]), np.array([0.5, 0.5]), axis.get_proj()
    )
    # A step along x2 must move a point mostly upward on the screen.
    assert y[1] - y[0] > abs(x[1] - x[0])


def test_measure_variable_matrix_plots_each_measure_against_each_variable() -> None:
    """Two measures and three variables give a two-by-three grid of the right pairs."""
    designs = np.arange(12.0).reshape(4, 3)
    measures = np.column_stack((designs[:, 0] ** 2, -designs[:, 2]))
    figure = plot_data_scatter_full(designs, measures, pairs="measure_variable")
    try:
        assert len(figure.axes) == 6
        for index, axis in enumerate(figure.axes):
            # Row i holds measure i and column j design variable j, in row-major order.
            row, column = divmod(index, 3)
            (points,) = axis.collections
            expected = np.column_stack((designs[:, column], measures[:, row]))
            assert_allclose(np.asanyarray(points.get_offsets()), expected)
    finally:
        plt.close(figure)
    with pytest.raises(ValueError, match="pairs"):
        plot_data_scatter_full(designs, measures, pairs="diagonal")


def test_progress_map_without_violations_leaves_the_figure_corner_blank() -> None:
    """A progress map without violations draws no stray marker in the figure corner."""
    (figure,) = plot_top_down_iteration_progress(single_iteration_result(2), interpolation_points=5)
    try:
        figure.canvas.draw()
        # The fixture keeps no measures, so no violation cross shows. An unclipped empty
        # scatter would draw one marker at the figure corner.
        assert isinstance(figure.canvas, FigureCanvasAgg)
        buffer_rgba: Callable[[], memoryview] = figure.canvas.buffer_rgba
        pixels = np.asarray(buffer_rgba())[-12:, :12, :3]
        background = np.round(255 * np.asarray(to_rgb(figure.get_facecolor())))
        assert np.all(pixels == background)
    finally:
        plt.close(figure)


class SphereClassifier:
    """Score designs by 0.5 minus their squared distance from the origin (accepted inside)."""

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        """Return 0.5 - |x|**2, positive inside the sphere of radius sqrt(0.5)."""
        return 0.5 - np.sum(np.asarray(design_samples) ** 2, axis=1)


def test_three_dimensional_classifier_markers_behind_the_surface_are_dimmed() -> None:
    """A design behind the three-dimensional decision surface is dimmed; one in front is not."""
    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    elevation, azimuth = np.radians(24.0), np.radians(-55.0)
    camera = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    # From the default camera, the near half of the sphere (radius 0.71) hides the origin.
    # The design 0.95 * camera lies outside the sphere, on the camera side.
    samples = np.vstack((np.zeros((1, 3)), 0.95 * camera, corners))
    labels = np.r_[True, np.zeros(9, dtype=bool)]
    plot_classifier_decision_boundary_3d(axis, SphereClassifier(), samples, resolution=15)
    accepted, rejected, _ = plot_classifier_training_data_3d(
        axis, SphereClassifier(), samples, labels, support_vectors=np.empty((0, 3))
    )
    # The returned artists keep every point; markevery selects the markers in front.
    assert isinstance(accepted, Line3D)
    assert isinstance(rejected, Line3D)
    assert_allclose(np.asarray(accepted.get_data_3d()).T, samples[:1])
    assert list(accepted.get_markevery()) == []
    assert 0 in list(rejected.get_markevery())
    dimmed = [line for line in axis.lines if line.get_label() == "_nolegend_"]
    assert any(0 in list(line.get_markevery()) for line in dimmed)


def test_classifier_slices_locate_the_boundary_at_each_slice_height() -> None:
    """Classifier slices cross at x1 + x2 = 1.25 and 0.75 and put designs in the right slab."""
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    labels = corners.sum(axis=1) > 1.5
    # The score x1 + x2 + x3 - 1.5 is zero at x1 + x2 = 1.5 - x3 on the slices x3 = 0.25, 0.75.
    figure = plot_classifier_slices(
        PlanarClassifier(), corners, labels, slices=2, resolution=11, support_vectors=[]
    )
    try:
        assert len(figure.axes) == 2
        for axis, coordinate_sum in zip(figure.axes, (1.25, 0.75), strict=True):
            (contour,) = [
                item
                for item in axis.collections
                if isinstance(item, QuadContourSet) and not item.filled
            ]
            assert_sum_contour(contour, coordinate_sum)
        first_points = np.vstack(
            [
                np.column_stack([np.asarray(values, dtype=float) for values in line.get_data()])
                for line in figure.axes[0].lines
                if np.asarray(line.get_xdata()).size
            ]
        )
        # The first slab holds the four corners with x3 = 0, each drawn once.
        assert sorted(first_points.tolist()) == [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    finally:
        plt.close(figure)


def test_classifier_slices_put_at_most_max_columns_panels_in_a_row() -> None:
    """Four classifier slices with ``max_columns=2`` fill two rows of two panels."""
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    labels = corners.sum(axis=1) > 1.5
    figure = plot_classifier_slices(
        PlanarClassifier(),
        corners,
        labels,
        slices=4,
        resolution=11,
        support_vectors=[],
        max_columns=2,
    )
    try:
        # The panels of one row share their grid row, so two rows hold two panels each.
        rows = []
        for axis in figure.axes:
            spec = axis.get_subplotspec()
            assert spec is not None
            rows.append(spec.rowspan.start)
        assert sorted(rows) == [0, 0, 1, 1]
    finally:
        plt.close(figure)


def test_classifier_slices_legend_lists_the_boundary_when_the_first_slice_has_none() -> None:
    """The slice legend names the boundary and regions although the first slice is uniform."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    samples = np.vstack((np.zeros((1, 3)), corners))
    labels = np.r_[True, np.zeros(8, dtype=bool)]
    # With six slabs on [-1, 1], the first slice lies at x3 = -0.83, outside the sphere of
    # radius 0.71, so it has no boundary. The legend collects entries from all panels.
    figure = plot_classifier_slices(
        SphereClassifier(), samples, labels, slices=6, resolution=21, support_vectors=[]
    )
    try:
        labels_shown = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        assert any(text.startswith("decision boundary") for text in labels_shown)
        assert any(text.startswith("predicted rejected") for text in labels_shown)
        assert "outside the prediction range (training extrema)" in labels_shown
        first = figure.axes[0]
        assert not [item for item in first.collections if isinstance(item, QuadContourSet)]
        # The uniform first slice still shows the grey region outside the training box.
        assert any(
            patch.get_transform().contains_branch(first.transAxes) for patch in first.patches
        )
    finally:
        plt.close(figure)


def test_scatter_matrix_counts_a_sample_with_a_missing_measure_once() -> None:
    """A NaN measure hides one sample from several panels, and the note counts it once."""
    figure = plot_data_scatter_full(
        np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]), np.array([2.0, np.nan, 3.0])
    )
    try:
        footer = figure.get_supxlabel()
        assert "samples shown: 2; omitted from at least one panel as nonfinite: 1" in footer
    finally:
        plt.close(figure)
