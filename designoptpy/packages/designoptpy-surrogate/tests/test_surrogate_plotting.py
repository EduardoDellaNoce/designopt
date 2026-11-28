# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test surrogate, classifier, data, and learning-progress plots through public geometry.

Coordinate-sum and affine models give formula-based crossings, contours, and planes.
The tests compare public plot coordinates with those boundaries in one, two, and three free
dimensions.
Each test closes the figures it creates and leaves caller figures open.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Never, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection
from matplotlib.colors import to_rgb
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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
    """Check a formula-based planar polygon from two public camera projections.

    Parameters
    ----------
    surface : Poly3DCollection | Sequence[Poly3DCollection]
        One or more three-dimensional boundary surface collections on the same axes.
    corners : np.ndarray
        Finite three-dimensional polygon corners defining the expected planar surface.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rendered triangle paths must stay inside the expected polygon and reach every corner. Two
    views distinguish spatial coordinates without depending on Matplotlib's private storage or
    triangulation order.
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
    """Return manually specified unit-cube intersections of the plane x + y + z = level.

    Parameters
    ----------
    level : float
        Supported plane level: 0.4, 0.5, 1.25, or 1.5.

    Returns
    -------
    np.ndarray
        Three or six polygon corners, with shape (n_corners, 3), on the requested sum plane.
    """
    corners = {
        0.4: [[0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]],
        0.5: [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        1.25: [[1, 0.25, 0], [0.25, 1, 0], [0, 1, 0.25], [0, 0.25, 1], [0.25, 0, 1], [1, 0, 0.25]],
        1.5: [[1, 0.5, 0], [0.5, 1, 0], [0, 1, 0.5], [0, 0.5, 1], [0.5, 0, 1], [1, 0, 0.5]],
    }
    return np.asarray(corners[level], dtype=float)


def assert_sum_contour(contour: QuadContourSet, coordinate_sum: float) -> None:
    """Require a nondegenerate formula-based contour x + y = sum across the unit square.

    Parameters
    ----------
    contour : QuadContourSet
        Rendered two-dimensional contour to inspect through its public paths.
    coordinate_sum : float
        Coordinate sum defining the analytic line within the unit square.

    Returns
    -------
    None
        No return value.
    """
    vertices = np.concatenate([path.vertices for path in contour.get_paths()])
    assert vertices.size
    assert_allclose(vertices.sum(axis=1), coordinate_sum, atol=1e-10)
    expected_extent = [max(0.0, coordinate_sum - 1.0), min(1.0, coordinate_sum)]
    assert_allclose([vertices[:, 0].min(), vertices[:, 0].max()], expected_extent, atol=1e-10)


def contours_of(figures: Sequence[Figure]) -> list[QuadContourSet]:
    """Return the contour line sets drawn on every axes of the figures.

    Parameters
    ----------
    figures : Sequence[Figure]
        Figures whose public axes collections are searched; no new figure is created.

    Returns
    -------
    list[QuadContourSet]
        The line contour sets on the figures. Filled contour sets, such as the shading of a
        predicted violation region, are left out.
    """
    return [
        artist
        for figure in figures
        for axis in figure.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet) and not artist.filled
    ]


def surfaces_of(figures: Sequence[Figure], gid: str | None = None) -> list[Poly3DCollection]:
    """Return the surface collections drawn on the figures, optionally with one identifier.

    Parameters
    ----------
    figures : Sequence[Figure]
        Figures whose public axes collections are searched; no new figure is created.
    gid : str | None, default=None
        Public artist group identifier to retain; None accepts every surface group.

    Returns
    -------
    list[Poly3DCollection]
        The surface collections drawn on the figures, optionally with one identifier.
    """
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
        """Retain the supplied training designs.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        CoordinateSumModel
            This instance after accepting the supplied observations.
        """
        self.design_samples = np.asarray(design_samples, dtype=float)
        return self

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the coordinate sum of every queried design.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The coordinate sum of every queried design.
        """
        return Prediction(np.sum(np.asarray(design_samples, dtype=float), axis=1, keepdims=True))


@dataclass(slots=True)
class ScaledSumModel:
    """Predict output k (counted from one) as k times the coordinate sum."""

    design_samples: FloatArray
    measures: FloatArray | None = None

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return scaled coordinate sums for every output.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            Scaled coordinate sums for every output.
        """
        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        columns = 2 if self.measures is None else self.measures.shape[1]
        return Prediction(np.column_stack([float(index + 1) * total for index in range(columns)]))


@dataclass
class AffineField:
    """Predict the first coordinate times a response scale."""

    design_samples: np.ndarray
    scale: float = 1.0

    def predict(self, x: np.ndarray) -> Prediction:
        """Return the scaled first coordinate.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.

        Returns
        -------
        Prediction
            The scaled first coordinate.
        """
        return Prediction(self.scale * x[:, :1])


class PlanarClassifier:
    """Score designs by their coordinate sum minus half the dimension."""

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        """Return coordinate sum minus half the dimension as a signed planar decision score.

        Parameters
        ----------
        design_samples : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``np.sum(design_samples, axis=1) - design_samples.shape[1] / 2.0``, using the controlled
            values described above.
        """
        return np.sum(design_samples, axis=1) - design_samples.shape[1] / 2.0


class RowCountingSumModel:
    """Predict the coordinate sum as one measure and record the rows of every call."""

    def __init__(self, design_samples: FloatArray) -> None:
        """Store the training designs and start an empty call record.

        Parameters
        ----------
        design_samples : FloatArray
            Training designs, one row per design; they define the plotted box.

        Returns
        -------
        None
            No return value.
        """
        self.design_samples = np.asarray(design_samples, dtype=float)
        self.calls: list[int] = []

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Record the row count of the call and return the coordinate sum of each row.

        Parameters
        ----------
        design_samples : FloatArray
            Query designs, one row per design.

        Returns
        -------
        Prediction
            One column: the coordinate sum of each queried design.
        """
        rows = np.asarray(design_samples, dtype=float)
        self.calls.append(rows.shape[0])
        return Prediction(np.sum(rows, axis=1, keepdims=True))


class RowCountingPlanarClassifier(PlanarClassifier):
    """Score designs as :class:`PlanarClassifier` and record the rows of every call."""

    def __init__(self) -> None:
        """Start an empty call record.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.calls: list[int] = []

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        """Record the row count of the call and return the planar scores.

        Parameters
        ----------
        design_samples : np.ndarray
            Query designs, one row per design.

        Returns
        -------
        np.ndarray
            The coordinate sum minus half the dimension, one score per design.
        """
        self.calls.append(design_samples.shape[0])
        return super().decision_function(design_samples)


class FirstCoordinateModel:
    """Retain observations and predict the first coordinate with unit uncertainty."""

    def __init__(self) -> None:
        """Initialize empty retained designs and measures for the first-coordinate predictor.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> FirstCoordinateModel:
        """Copy the supplied design rows and retain their aligned output matrix.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        FirstCoordinateModel
            This instance after accepting the supplied observations.
        """
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FirstCoordinateModel:
        """Return a new model containing the previous observations and the supplied new rows.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        FirstCoordinateModel
            A new model containing the previous observations and the supplied new rows.
        """
        assert self.design_samples is not None and self.measures is not None
        return FirstCoordinateModel().fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the first design coordinate as the mean with unit standard deviation.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The first design coordinate as the mean with unit standard deviation.
        """
        mean = np.asarray(designs, dtype=float)[:, :1]
        return Prediction(mean, np.ones_like(mean))


def single_iteration_result(dimension: int) -> TopDownActiveLearningResult:
    """Build a one-round top-down result for the coordinate sum on the unit cube.

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates supported by the controlled fixture.

    Returns
    -------
    TopDownActiveLearningResult
        A one-round top-down result for the coordinate sum on the unit cube.
    """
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

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates supported by the controlled fixture.
    rounds : int, default=3
        Positive number of synthetic iteration records, each containing a model snapshot.

    Returns
    -------
    TopDownActiveLearningResult
        A result with outputs s and 2s, where s is the coordinate sum.

    Notes
    -----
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


def test_surrogate_boundary_locates_both_quadratic_roots() -> None:
    """Quadratic interpolation locates both roots of x squared equal to 0.25.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent one-dimensional quadratic boundary plotting from omitting either analytic
    root.
    """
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
    """The crossing of y = x with the level 0.5 is drawn at x = 0.5 and the requested height.

    Parameters
    ----------
    options : dict[str, float]
        Case value: ``{'y_value': 2.5}``, ``{}``.
    expected_y : float
        Case value: ``2.5``, ``0.0``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent one-dimensional crossings from ignoring the requested or default display
    height.
    """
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
    """A two-dimensional contour is drawn, and a root on a grid node appears once.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent contour plotting from returning unusable artists or duplicating an exact
    grid-node root.
    """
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
    """Off-grid roots remain at x = 0 despite sign-product underflow or overflow.

    Parameters
    ----------
    scale : float
        Case value: ``1.0``, ``1e-200``, ``1e+200``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent tiny or huge affine response scales from shifting off-grid boundary roots.
    """
    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes, AffineField(np.array([[-1.0], [1.0]]), scale), 0.0, interpolation_points=4
    )
    assert_allclose(artists[0].get_xdata(), [0.0], atol=1e-12)


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1)])
def test_boundary_fixed_slice_accepts_vector_orientations(shape: tuple[int, ...]) -> None:
    """With fixed coordinates 0.1 and 0.2, the sum 0.75 has its root at x = 0.45.

    Parameters
    ----------
    shape : tuple[int, ...]
        Case value: ``(3,)``, ``(1, 3)``, ``(3, 1)``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent fixed-coordinate vector orientation from changing the displayed boundary
    location.

    The fixed coordinates sum to 0.3. Subtracting them from the requested total 0.75 gives the
    free-coordinate root 0.45.
    """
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

    Parameters
    ----------
    dimension : int
        Case value: ``3``, ``4``.
    displayed_sum : float
        Case value: ``1.5``, ``1.25``.
    resolution : int
        Case value: ``6``, ``5``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Fixing the fourth coordinate at 0.25 reduces the displayed coordinate sum from 1.5 to 1.25. Both
    planes must retain their extent and supplied style.

    Regression: Prevent fixed slices or unrestricted three-dimensional plotting from truncating
    sum planes or losing styles.
    """

    class FixedSliceModel(CoordinateSumModel):
        """Reject queries outside the caller's fixed quarter-unit slice."""

        def predict(self, design_samples: FloatArray) -> Prediction:
            """Evaluate the coordinate sum on the requested fixed slice.

            Parameters
            ----------
            design_samples : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Evaluate the coordinate sum on the requested fixed slice.
            """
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


def test_isosurface_points_set_only_the_three_dimensional_grid() -> None:
    """``isosurface_points=3`` predicts a 3 x 3 x 3 grid; the default uses the common points.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The three-coordinate route ignored ``isosurface_points``, or the option
    changed the default surface that ``interpolation_points`` defines.

    The model records the number of predicted rows of each call.
    """

    class CountingSumModel(CoordinateSumModel):
        """Record the number of predicted rows of each call."""

        rows: list[int]

        def predict(self, design_samples: FloatArray) -> Prediction:
            """Record the row count and return the coordinate sum.

            Parameters
            ----------
            design_samples : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                The coordinate sum of every queried design.
            """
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
        """Fail as a model whose output 1 cannot be predicted.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Raises
        ------
        ValueError
            Always, because output 1 is unavailable.
        """
        raise ValueError("output 1 is unavailable")

    def predict_selected(
        self, design_samples: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Return the first coordinate as the prediction of output 0.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measure_index : MeasureSelection
            Zero-based output selection; only output 0 is available.

        Returns
        -------
        Prediction
            One mean column: the first coordinate of each design.
        """
        assert measure_index == 0
        return Prediction(np.asarray(design_samples, dtype=float)[:, :1].copy())


def overflowing_second_output_gp() -> GaussianProcessSurrogate:
    """Fit a two-output GP whose second mean overflows float64 far from the data.

    No inputs.

    Returns
    -------
    GaussianProcessSurrogate
        Fitted model with fixed covariance settings and a linear trend. Output 0 has the
        mean ``x``. Output 1 has the mean ``1e150 * x``, which overflows near ``x = 1e160``,
        so a prediction of output 1 there raises ``"prediction mean is not finite"``.
    """
    x = np.linspace(0.0, 1.0, 6)[:, None]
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
    """The boundary of output 0 is drawn although output 1 cannot be predicted.

    Parameters
    ----------
    make_model : Callable[[], GaussianProcessSurrogate | FirstOutputOnlyModel]
        Case value: a GP that provides ``predict_mean``, or a model that provides only
        ``predict_selected``.
    wrapped : bool
        Case value: plot the model directly, or through the ``AcquisitionModel`` wrapper of
        ``train_top_down``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The mean-only route of one output predicted every output, directly or
    through the wrapper, so an output that the plot does not read raised its error.

    Output 0 is the first coordinate, so the level ``5e159`` crosses at ``x = 5e159``.
    """
    model = make_model()
    plotted = AcquisitionModel(model) if wrapped else model
    artists = plot_surrogate_boundary(
        Figure().subplots(),
        plotted,
        5e159,
        domain_bounds=np.array([[0.0], [1e160]]),
        interpolation_points=5,
    )
    crossings = np.concatenate([artist.get_xdata() for artist in artists])
    assert_allclose(crossings, [5e159], rtol=1e-9)


@pytest.mark.parametrize("measure_index", [-1, 2])
@pytest.mark.parametrize("mean_capability", [True, False], ids=["predict-mean", "predict"])
def test_boundary_plot_rejects_negative_and_unavailable_output_indices(
    measure_index: int, mean_capability: bool
) -> None:
    """A negative or unavailable output index of a two-output model raises IndexError.

    Parameters
    ----------
    measure_index : int
        Case value: ``-1`` (negative) or ``2`` (one past the last output).
    mean_capability : bool
        Case value: a GP, which provides ``predict_mean``, or a polynomial model, which
        provides only ``predict``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The mean-only route selected an output from the end for a negative index,
    or raised ValueError instead of IndexError for an unavailable index.
    """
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
    """Four free variables exceed the supported plotting dimensions and raise an error.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent unsupported plots with more than three free coordinates from being accepted.
    """
    model = CoordinateSumModel(np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))
    axes = plt.figure().add_subplot(projection="3d")
    with pytest.raises(ValueError):
        plot_surrogate_boundary(axes, model, 1.5, interpolation_points=3)


def test_boundary_failure_preserves_existing_artists_on_borrowed_axes() -> None:
    """An invalid artist option cannot destroy the caller's plotted data.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent failed boundary drawing from removing existing caller-owned artists.
    """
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
    """A three-by-three grid of the score x places the 0.25 contour at x = 0.25.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent classifier contour interpolation from shifting a known affine score level.
    """

    @dataclass
    class FirstCoordinateScore:
        """Use the first coordinate as the score over stored sample-major design_samples."""

        design_samples: FloatArray

        def decision_function(self, designs: FloatArray) -> FloatArray:
            """Return the first coordinate as the signed classifier score for each query.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            FloatArray
                ``designs[:, 0]``.
            """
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
    """The supplied plotting style preserves the contour where coordinate sums equal one.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent configured classifier contour styles from changing the analytic boundary
    geometry.
    """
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
    """A styled surface retains its unit-cube sum plane on borrowed axes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent three-dimensional classifier surfaces from detaching from caller axes or
    losing geometry and styles.
    """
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

    Parameters
    ----------
    origin : float
        Case value: ``0.0``, ``1000000.0``.
    scale : float
        Case value: ``1.0``, ``1e-08``.
    score_scale : float
        Case value: ``1.0``, ``1e-200``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The zero score occurs at normalized x = 0.5. Tiny scores make products of same-sign corner
    scores underflow, which must not create extra crossings.

    Regression: Prevent coordinate translation, geometry scaling, or tiny scores from adding
    false surface crossings.
    """
    samples = origin + scale * np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    corners = origin + scale * np.array(
        [[0.5, 0.0, 0.0], [0.5, 0.0, 1.0], [0.5, 1.0, 0.0], [0.5, 1.0, 1.0]]
    )

    class Plane:
        """Expose the analytic score for the normalized x = 0.5 plane."""

        def decision_function(self, points: np.ndarray) -> np.ndarray:
            """Return scaled signed distance along the normalized x coordinate.

            Parameters
            ----------
            points : np.ndarray
                Finite real query coordinates, with one row per point.

            Returns
            -------
            np.ndarray
                ``score_scale * ((points[:, 0] - origin) / scale - 0.5)``, using the controlled
                values described above.
            """
            return score_scale * ((points[:, 0] - origin) / scale - 0.5)

    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    surface = plot_classifier_decision_boundary_3d(axis, Plane(), samples, resolution=4)
    assert surface.axes is axis
    assert_surface_projects_to_polygon(surface, corners)


def test_bad_score_shape_is_rejected() -> None:
    """A score function that returns one row too few is rejected.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed classifier score rows from reaching boundary rendering.
    """

    class BadClassifier:
        """Return one fewer score row than requested to test classifier-grid validation."""

        def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
            """Return one score row fewer than requested to simulate malformed classifier output.

            Parameters
            ----------
            design_samples : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            np.ndarray
                ``np.ones((design_samples.shape[0] - 1, 1))``.
            """
            return np.ones((design_samples.shape[0] - 1, 1))

    _, axes = plt.subplots()
    with pytest.raises(ValueError):
        plot_classifier_decision_boundary_2d(
            axes, BadClassifier(), [[0.0, 0.0], [1.0, 1.0]], resolution=5
        )


def draw_batched_boundary(case: str, batch_size: int | None) -> tuple[list[int], np.ndarray]:
    """Draw the boundary of one batching case on new axes and close the figure.

    Parameters
    ----------
    case : str
        ``"level set"`` (coordinate-sum model, two free coordinates, 5 points per axis),
        ``"classifier 2d"`` (planar classifier, resolution 5), or ``"classifier 3d"``
        (planar classifier, resolution 3).
    batch_size : int | None
        ``prediction_batch_size`` of the plot call.

    Returns
    -------
    tuple[list[int], np.ndarray]
        The row count of every model or classifier call, in call order, and the drawn
        vertices: the contour path vertices in two dimensions, or the projected surface
        path vertices after one draw in three dimensions.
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
        paths = cast(QuadContourSet, artists[0]).get_paths()
    plt.close(figure)
    return calls, np.concatenate([path.vertices for path in paths])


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
    """Each grid prediction call receives at most ``prediction_batch_size`` rows, in order.

    Parameters
    ----------
    case : str
        Plot function and grid of :func:`draw_batched_boundary`.
    batch_size : int
        Largest number of grid designs per call.
    expected : list[int]
        Row counts of the calls: the grid has 25 (5**2), 25 (5**2), or 27 (3**3) designs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A grid of ``n`` designs splits into ``ceil(n / b)`` consecutive batches, the last with
    the remaining rows. The coordinate-sum model and the planar classifier compute each
    row on its own, so the batched grid gives the same values, and the drawn contour or
    surface equals the one of a single call (``prediction_batch_size=None``). The batch
    counts are also cases of ``G151-prediction-batches.json``.

    Regression: Prevent the boundary plots from predicting the whole grid in one call or
    from writing the batch results back in another order.
    """
    calls, vertices = draw_batched_boundary(case, batch_size)
    assert calls == expected
    whole_calls, whole_vertices = draw_batched_boundary(case, None)
    assert whole_calls == [sum(expected)]
    assert_allclose(vertices, whole_vertices, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("value,error", [(0, ValueError), (True, TypeError), (2.5, TypeError)])
def test_boundary_batch_size_is_validated(value: object, error: type[Exception]) -> None:
    """An invalid ``prediction_batch_size`` raises before any model or classifier call.

    Parameters
    ----------
    value : object
        Invalid batch size: zero, a Boolean, or a fraction.
    error : type[Exception]
        Expected exception type: ``ValueError`` for a value below one and ``TypeError`` for
        a value that is not an integer.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The batch size is a count of rows, so a Boolean or a float is the wrong kind and zero
    lies outside the domain.

    Regression: Prevent invalid batch sizes from reaching the model, where they would
    give empty or fractional row slices.
    """
    unit = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    model = RowCountingSumModel(unit[:, :2])
    classifier = RowCountingPlanarClassifier()
    _, axes = plt.subplots()
    axes_3d = plt.figure().add_subplot(projection="3d")
    with pytest.raises(error, match="prediction_batch_size"):
        plot_surrogate_boundary(axes, model, 1.0, prediction_batch_size=value)
    with pytest.raises(error, match="prediction_batch_size"):
        plot_classifier_decision_boundary_2d(
            axes, classifier, unit[:, :2], prediction_batch_size=value
        )
    with pytest.raises(error, match="prediction_batch_size"):
        plot_classifier_decision_boundary_3d(axes_3d, classifier, unit, prediction_batch_size=value)
    assert model.calls == []
    assert classifier.calls == []


def test_real_classifier_training_composes_with_boundary_plotting() -> None:
    """Fit square-corner labels and render their separating line at x = 0.5.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The symmetric training data place the linear support-vector machine (SVM) boundary halfway
    between the two x coordinates.

    Regression: Prevent fitted classifier integration from losing the separating line or original
    support-vector coordinates.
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
    """The support-vector machine (SVM) training-data routes keep true labels, false labels, and
    support points distinct.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Support vectors are selected training points that define the fitted SVM boundary.

    Regression: Prevent training plots from mixing true labels, false labels, and support-vector
    coordinates.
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
    """Per-series styles override overall styles without moving support vectors.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent overall plot styles from overriding per-series styles or moving
    support-vector data.
    """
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


# Cases of G152-positive-class.json: labels, positive class, accepted rows, rejected rows,
# and the legend texts of both groups. The samples are the rows of _GROUP_SAMPLES.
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
    """The rows equal to the positive class form the accepted group, all others the rejected.

    Parameters
    ----------
    labels : np.ndarray
        Boolean, numeric, or text labels, one per row of ``_GROUP_SAMPLES``; the empty
        case uses no row.
    positive_class : bool | int | str | None
        Explicit positive class, or None for the default of the label kind.
    accepted_rows : list[int]
        Rows of ``_GROUP_SAMPLES`` expected in the accepted group.
    accepted_label, rejected_label : str
        Expected legend texts of the two groups.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The default selects True, the largest number (1 of -1 and 1), or the last text in
    code-point order (``"good"`` after ``"bad"``). Boolean labels name the complementary
    value; two other labels read "other labels". Numeric labels without rows select no
    class. These are the cases of ``G152-positive-class.json``.

    Regression: Prevent nonzero or nonempty labels from all being drawn as accepted, and
    prevent an empty training set from failing in the default-class step.
    """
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
        assert_allclose(
            np.column_stack(artist.get_data()).reshape(-1, 2), samples[rows], atol=1e-12
        )
        assert artist.get_label() == label


def test_positive_class_errors() -> None:
    """An absent class, a class of another kind, and a NaN label raise before drawing.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A text class must equal one of the text labels, a numeric label set needs a numeric
    class, and NaN equals no class, so a NaN label cannot be grouped.

    Regression: Prevent a mistyped or absent positive class from silently drawing empty
    groups.
    """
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


@pytest.mark.parametrize("skip_lower_triangle,pairs", [(True, 3), (False, 6)])
def test_scatter_matrix_holds_one_axes_per_plotted_pair(
    skip_lower_triangle: bool, pairs: int
) -> None:
    """Three data columns give 3 upper-triangle pairs, or 6 off-diagonal pairs.

    Parameters
    ----------
    skip_lower_triangle : bool
        Case value: ``True`` or ``False``.
    pairs : int
        Expected number of plotted column pairs: ``3 * 2 / 2`` or ``3 * 2``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the scatter matrix from adding empty axes to its figure or from
    losing a plotted pair.
    """
    figure = plot_data_scatter_full(
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        np.array([2.0, 3.0]),
        skip_lower_triangle=skip_lower_triangle,
    )
    assert len(figure.axes) == pairs
    assert all(axis.has_data() for axis in figure.axes)


def test_data_cross_validation_and_section_plots_show_the_affine_data() -> None:
    """Scatter, held-out prediction, and section plots all reproduce y = 2x + 3.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent scatter, validation, and section plots from swapping coordinates or changing
    affine response values.
    """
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
        """Collect figure artists carrying the requested public group identifier.

        Parameters
        ----------
        figure : Figure
            Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
            interface (GUI) window.
        gid : str
            Public artist group identifier to retain; None accepts every surface group.

        Returns
        -------
        list[Collection]
            ``[a for axis in figure.axes for a in axis.collections if a.get_gid() == gid]``.
        """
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
    """The third output's section through the center is 3 * (x + 0.5).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent output-section plotting from using another output or the wrong
    fixed-coordinate slice.
    """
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


@pytest.mark.parametrize(("deviation", "narrow"), [(1e307, False), (1e305, True)])
def test_section_band_note_holds_when_the_axis_span_overflows(
    deviation: float, narrow: bool
) -> None:
    """The narrow-band note follows the band width when the axis span exceeds the float limit.

    Parameters
    ----------
    deviation : float
        Constant prediction standard deviation. The band full width is ``4 * deviation``:
        20 % of the axis range for 1e307 and 0.2 % for 1e305.
    narrow : bool
        Whether the band is below 2 % of the axis range, so the note must name it.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The training measures -1e308 and 1e308 give the axis ends (-1e308, 1e308). Their
    difference overflows to infinity, although both ends are finite. Matplotlib's own
    autoscaling also subtracts these data limits and emits an overflow RuntimeWarning. The
    test ignores warnings that Matplotlib modules emit and makes every other RuntimeWarning
    an error. The figure is not drawn: the Matplotlib tick locator cannot place ticks on a
    span beyond the float limit.

    Regression: Prevent an overflowing axis span from marking a wide band as narrower than
    2 %, removing its edge lines, and emitting an overflow RuntimeWarning from the section
    view.
    """

    class WideRange:
        """Predict a zero mean and a constant deviation for the measures -1e308 and 1e308."""

        design_samples = np.array([[0.0], [1.0]])
        measures = np.array([[-1e308], [1e308]])

        def predict(self, designs: FloatArray) -> Prediction:
            """Return a zero mean and the constant standard deviation of the test case.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Zero means and the standard deviations ``deviation``, one row per design.
            """
            rows = np.asarray(designs).shape[0]
            return Prediction(
                np.zeros((rows, 1)),
                np.full((rows, 1), deviation),
                uncertainty_kind="response",
            )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Filters added later take precedence over the error filter above.
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"matplotlib\.")
        figure = plot_surrogate_sections(WideRange(), interpolation_points=5)
    axis = figure.axes[0]
    low, high = axis.get_ylim()
    assert np.isfinite([low, high]).all()
    assert ("narrower than 2 %" in axis.get_title()) is narrow
    edges = np.asarray(axis.collections[0].get_edgecolor())
    assert (edges.size > 0 and bool(np.all(edges[:, 3] > 0.0))) is not narrow


def test_failed_section_predictions_do_not_leak_figures() -> None:
    """A failed plot closes the figures that the plotting function created.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent prediction failures during section plotting from leaking figures.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    class Broken:
        """Expose stored training arrays but fail every prediction to test error propagation."""

        design_samples = model.design_samples
        measures = model.measures

        def predict(self, designs: np.ndarray) -> Never:
            """Raise ValueError to simulate a prediction failure during figure construction.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Never
                Does not return. Raises ValueError when invoked.

            Raises
            ------
            ValueError
                The deliberate failure occurs whenever this callback is invoked.
            """
            raise ValueError("prediction failure")

    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="prediction"):
        plot_surrogate_sections(Broken())
    assert set(plt.get_fignums()) == before


def test_two_dimensional_progress_draws_both_limit_contours() -> None:
    """The limits 0.5 and 1.5 become the contours x + y = 0.5 and x + y = 1.5.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent two-dimensional progress plots from omitting either response-limit contour.
    """
    contours = contours_of(
        plot_top_down_iteration_progress(single_iteration_result(2), interpolation_points=8)
    )
    for level in (0.5, 1.5):
        selected = [contour for contour in contours if np.allclose(contour.levels, [level])]
        assert selected
        for contour in selected:
            assert_sum_contour(contour, level)


@pytest.mark.parametrize("domain", ["training", "design_space"])
def test_progress_snapshot_without_training_designs_is_rejected(domain: str) -> None:
    """A model snapshot with zero training designs raises a ValueError before any figure.

    Parameters
    ----------
    domain : str
        Plot domain, ``"training"`` or ``"design_space"``; both reject the snapshot.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The snapshot model of the one round holds training designs of shape ``(0, 2)``. It has no
    training range and no training markers, so the call raises with the text of DesignOptRs
    and opens no figure.

    Regression: The training domain failed with a NumPy reduction error, and the design-space
    domain drew a figure from a model without training designs.
    """
    result = single_iteration_result(2)
    empty = CoordinateSumModel(np.empty((0, 2)))
    snapshot = replace(result.iterations[0], model_before_update=empty)
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="progress snapshots must hold at least one training"):
        plot_top_down_iteration_progress(
            replace(result, iterations=(snapshot,)), plot_domain=domain, interpolation_points=5
        )
    assert set(plt.get_fignums()) == before


def test_three_dimensional_progress_draws_both_limit_boundaries() -> None:
    """Finite lower and upper limits become isosurfaces with their own artist options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An isosurface contains points with the same predicted response.

    Regression: Prevent three-dimensional progress plots from omitting lower or upper
    response-limit surfaces.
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
    """Each output keeps its own boundaries: 0.8 and 2.5 on 2s are the sums 0.4 and 1.25.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent multioutput two-dimensional progress from sharing the wrong output limits.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One retained snapshot gives one figure per output, which keeps the isosurface work small.

    Regression: Prevent multioutput three-dimensional progress from losing or mixing per-output
    limit pairs.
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


def test_progress_plot_draws_only_the_selected_measures_and_iterations() -> None:
    """Output 2 at iterations 3 and 1 gives two figures, in measure and record order.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixture has two outputs and three rounds with snapshots, so the default draws six
    figures. The selection keeps one output and two rounds. The figure order follows the
    records, not the order of the selection. An iteration number that no record holds is an
    input error, not an empty selection.

    Regression: Prevent the progress selections from drawing unselected figures, losing the
    documented order, or silently ignoring a mistyped iteration number.
    """
    result = multi_output_result(2)
    figures = plot_top_down_iteration_progress(
        result, interpolation_points=4, measure_indices=[1], iterations=[3, 1]
    )
    titles = [figure.axes[0].get_title().split(",")[0] for figure in figures]
    assert titles == ["Iteration 1: $f_{2}$", "Iteration 3: $f_{2}$"]
    with pytest.raises(ValueError, match="iterations"):
        plot_top_down_iteration_progress(result, interpolation_points=4, iterations=[4])
    with pytest.raises(ValueError, match="measure_indices"):
        plot_top_down_iteration_progress(result, interpolation_points=4, measure_indices=[2])


def test_isosurface_points_are_validated() -> None:
    """A degenerate isosurface grid is rejected before any prediction.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent degenerate isosurface grids from reaching prediction work.
    """
    with pytest.raises(ValueError):
        plot_top_down_iteration_progress(single_iteration_result(3), isosurface_points=1)


@pytest.mark.parametrize(
    "domain,expected", [("training", [0.2, 0.8]), ("design_space", [0.0, 1.0])]
)
def test_two_dimensional_progress_contour_uses_the_explicit_plot_domain(
    domain: str, expected: list[float]
) -> None:
    """The displayed plane extent reflects training bounds or the full box.

    Parameters
    ----------
    domain : str
        Case value: ``'training'``, ``'design_space'``.
    expected : list[float]
        Case value: ``[0.2, 0.8]``, ``[0.0, 1.0]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent progress contours from ignoring the requested training or full-box display
    domain.
    """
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
    """The retained first-coordinate model has vertical limits and distinct sample sets.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent retained-history plots from losing model boundaries or misaligning initial
    and selected sample sets.
    """

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Select the two-dimensional midpoint with a unit acquisition score.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request containing the model, bounds, response region, generator, and
            eligibility controls.

        Returns
        -------
        CandidateSelection
            ``CandidateSelection(np.array([[0.5, 0.5]]), np.array([1.0]))``, using the controlled
            values described above.
        """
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
        contours = [
            item for item in collections if isinstance(item, QuadContourSet) and not item.filled
        ]
        for limit in (0.25, 0.75):
            contour = next(item for item in contours if np.isclose(item.levels[0], limit))
            vertices = np.vstack([path.vertices for path in contour.get_paths()])
            assert vertices.shape[0] > 0
            assert_allclose(vertices[:, 0], limit, atol=1e-12)
            assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-12)


def gid_offsets(figure: Figure, gid: str) -> np.ndarray:
    """Return the offsets of the first scatter of a figure that carries an identifier.

    Parameters
    ----------
    figure : Figure
        Figure whose axes collections are searched.
    gid : str
        Public artist group identifier, as passed in ``training_options`` or
        ``evaluated_options``.

    Returns
    -------
    np.ndarray
        Marker positions, one row per marker, shape ``(n_markers, 2)`` in a map.
    """
    collections = [item for axis in figure.axes for item in axis.collections]
    return np.asarray(next(item for item in collections if item.get_gid() == gid).get_offsets())


def progress_record(
    iteration: int,
    selected: list[list[float]],
    model: CoordinateSumModel | RowCountingSumModel | None,
) -> TopDownIteration:
    """Build one hand-made learning record on the unit square.

    Parameters
    ----------
    iteration : int
        One-based iteration number.
    selected : list[list[float]]
        Selected designs of the round, one row per design; an empty list for none.
    model : CoordinateSumModel | RowCountingSumModel | None
        Snapshot model stored in ``model_before_update``; None for no snapshot.

    Returns
    -------
    TopDownIteration
        Record whose selected measures are the coordinate sums of the selected designs.
    """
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
    """Build a hand-made top-down result: unit square, one measure, limits 0.5 and 1.5.

    Parameters
    ----------
    records : tuple[TopDownIteration, ...]
        Round records of the result.
    final_checkpoint : TopDownIteration | None, default=None
        Record of the final model update with its pre-update model.

    Returns
    -------
    TopDownActiveLearningResult
        Result whose initial designs are ``[[0, 0], [1, 1]]`` with their coordinate sums.
    """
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
    """A metrics-only run gives an observation-only figure and one missing-snapshot warning.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run keeps no model state (``METRICS_ONLY``), so its one record has no snapshot.
    The figure shows the measured designs before the round, which are the initial designs
    ``[[0, 0], [1, 1]]``, and the selected design ``[0.5, 0.5]``, and it draws no
    predicted contour.

    Regression: Prevent progress plots from raising or silently skipping rounds without a
    retained model, so that sparse histories can be inspected.
    """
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
    assert "model snapshot unavailable" in figure.axes[0].get_title()
    assert_allclose(gid_offsets(figure, "observed"), result.initial_designs, atol=1e-12)
    assert_allclose(gid_offsets(figure, "observed"), [[0.0, 0.0], [1.0, 1.0]], atol=1e-12)
    assert_allclose(gid_offsets(figure, "selected"), [[0.5, 0.5]], atol=1e-12)


def test_progress_plot_default_selection_and_final_checkpoint() -> None:
    """The default draws rounds with designs or a snapshot, and reads the final checkpoint.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Iteration 1 keeps a snapshot and one selected design, iteration 2 one selected design
    without a snapshot, and iteration 3 neither, so the default draws iterations 1 and 2.
    The observed designs of iteration 2 are the initial designs followed by the design
    selected in iteration 1. When ``final_checkpoint`` holds the snapshot of iteration 2,
    as a sparse policy with ``retain_final=True`` keeps it, both figures have predicted
    contours and no warning is emitted. An explicit selection draws iteration 3 too.

    Regression: Prevent the default selection from drawing empty rounds, and prevent a
    snapshot kept only in ``final_checkpoint`` from being ignored.
    """
    initial = np.array([[0.0, 0.0], [1.0, 1.0]])
    model = CoordinateSumModel(initial)
    second = progress_record(2, [[0.75, 0.5]], None)
    records = (
        progress_record(1, [[0.25, 0.5]], model),
        second,
        progress_record(3, [], None),
    )
    options = {"training_options": {"gid": "observed"}, "interpolation_points": 5}
    with pytest.warns(MissingModelSnapshotWarning, match=r"iterations \[2\]"):
        figures = plot_top_down_iteration_progress(unit_square_history(records), **options)
    titles = [figure.axes[0].get_title().split(",")[0] for figure in figures]
    assert titles == ["Iteration 1: $f_{1}$", "Iteration 2: $f_{1}$"]
    assert contours_of(figures[:1])
    assert not contours_of(figures[1:])
    assert "model snapshot unavailable" in figures[1].axes[0].get_title()
    assert_allclose(
        gid_offsets(figures[1], "observed"), [[0.0, 0.0], [1.0, 1.0], [0.25, 0.5]], atol=1e-12
    )
    checkpoint = replace(second, model_before_update=model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingModelSnapshotWarning)
        checkpointed = plot_top_down_iteration_progress(
            unit_square_history(records, final_checkpoint=checkpoint), **options
        )
    assert len(checkpointed) == 2
    assert all(contours_of([figure]) for figure in checkpointed)
    with pytest.warns(MissingModelSnapshotWarning, match=r"iterations \[3\]"):
        (explicit,) = plot_top_down_iteration_progress(
            unit_square_history(records), iterations=[3], **options
        )
    assert "model snapshot unavailable" in explicit.axes[0].get_title()
    assert not contours_of([explicit])


def test_progress_plot_figure_budget_raises_before_drawing() -> None:
    """Two requested figures with ``maximum_figures=1`` raise before any figure or prediction.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both records hold the same counting model, so a prediction before the budget check
    would show in its call record.

    Regression: Prevent the budget from being checked after figures are opened or models
    are queried.
    """
    model = RowCountingSumModel(np.array([[0.0, 0.0], [1.0, 1.0]]))
    records = (progress_record(1, [[0.5, 0.5]], model), progress_record(2, [[0.25, 0.5]], model))
    before = plt.get_fignums()
    with pytest.raises(ValueError, match=r"maximum_figures \(1\)"):
        plot_top_down_iteration_progress(unit_square_history(records), maximum_figures=1)
    assert plt.get_fignums() == before
    assert model.calls == []


def test_progress_plot_applies_figure_options_and_prediction_batches() -> None:
    """A 5 x 5 map with batch size 10 makes calls of 10, 10, and 5 rows at the given dpi.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The map grid has 25 designs, so batches of at most 10 rows give the calls 10, 10, 5
    (also a case of ``G151-prediction-batches.json``). The figure properties are applied
    to the created figure. A sequence of pairs is not a mapping.

    Regression: Prevent the progress plot from ignoring its figure options or from
    predicting the whole grid in one call.
    """
    model = RowCountingSumModel(np.array([[0.0, 0.0], [1.0, 1.0]]))
    result = unit_square_history((progress_record(1, [[0.5, 0.5]], model),))
    (figure,) = plot_top_down_iteration_progress(
        result, interpolation_points=5, prediction_batch_size=10, figure_options={"dpi": 72}
    )
    assert model.calls == [10, 10, 5]
    assert figure.dpi == 72
    with pytest.raises(TypeError, match="figure_options"):
        plot_top_down_iteration_progress(result, figure_options=[("dpi", 72)])


def test_cross_validation_residual_panels_show_prediction_minus_observation() -> None:
    """Each residual panel plots the held-out error against the observation, in one column.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A straight line fitted to a parabola and to a cubic leaves nonzero held-out errors.
    Both outputs are positive, so the logarithmic error metrics stay defined. With
    ``max_columns=1``, the comparison panels of both measures lie in one column, each
    followed by its residual panel.

    Regression: Prevent the residual option from plotting another quantity than predicted
    minus observed, or the column option from placing measures side by side.
    """
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    y = np.column_stack((x[:, 0] ** 2, x[:, 0] ** 3 + 2.0))
    validation = cross_validate(
        LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(0)
    )
    figure = plot_cross_validation_predictions(validation, show_residuals=True, max_columns=1)
    try:
        assert len(figure.axes) == 4
        for index in range(2):
            residual_axis = figure.axes[2 * index + 1]
            (points,) = residual_axis.collections
            truth = np.asarray(validation.true_measures)[:, index]
            error = np.asarray(validation.predictions)[:, index] - truth
            assert_allclose(points.get_offsets(), np.column_stack((truth, error)), atol=1e-12)
            low, high = residual_axis.get_ylim()
            assert low == pytest.approx(-high)
        figure.canvas.draw()
        lefts = {round(axis.get_position().x0, 6) for axis in figure.axes}
        assert len(lefts) == 1
    finally:
        plt.close(figure)


def affine_cross_validation() -> CrossValidationResult:
    """Cross-validate a line on y = 2x + 3 at nine points with three folds.

    No inputs.

    Returns
    -------
    CrossValidationResult
        Out-of-fold predictions, the zero-based fold of each row, and the pooled and
        per-fold metrics.
    """
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = 2.0 * x[:, 0] + 3.0
    return cross_validate(LinearSurrogate, x, y, data_validation_partition=3, rng=0)


def test_per_fold_panels_show_each_fold_with_its_metrics() -> None:
    """Each fold panel shows the held-out rows of its fold and the metrics of that fold.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Panel ``k`` must hold the rows whose ``fold_index`` is ``k``, compared through the
    result arrays, so the check does not depend on the fit. The three panels of the one
    measure share one range. A NaN coefficient of determination in the second fold
    record shows as "unavailable" in the second panel title only.

    Regression: Prevent the per-fold layout from pooling the folds, mixing the rows of
    two folds, or showing a metric of another fold.
    """
    result = affine_cross_validation()
    figure = plot_cross_validation_predictions(
        result, panels="per-fold", scatter_options={"gid": "held-out"}
    )
    assert len(figure.axes) == 3
    fold_index = np.asarray(result.fold_index)
    for fold, axis in enumerate(figure.axes):
        mask = fold_index == fold
        (points,) = [item for item in axis.collections if item.get_gid() == "held-out"]
        expected = np.column_stack(
            (np.asarray(result.true_measures)[mask, 0], np.asarray(result.predictions)[mask, 0])
        )
        assert_allclose(points.get_offsets(), expected, atol=1e-12)
        assert axis.get_title().startswith(f"fold {fold + 1}:")
        assert axis.get_xlim() == figure.axes[0].get_xlim()
        assert axis.get_ylim() == figure.axes[0].get_ylim()
    second = replace(result.fold_metrics[1], r_squared=np.array([np.nan]))
    changed = replace(result, fold_metrics=(result.fold_metrics[0], second, result.fold_metrics[2]))
    titles = [
        axis.get_title()
        for axis in plot_cross_validation_predictions(changed, panels="per-fold").axes
    ]
    assert ["unavailable" in title for title in titles] == [False, True, False]


def test_per_fold_panels_reject_missing_fold_metrics() -> None:
    """Per-fold titles need one metric record per fold; the layout name must be known.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Without fold records, a per-fold title has no metrics to show, so the call raises.
    Without metric titles, the same result draws one panel per fold. A layout name follows
    the choice-name rule, so the near miss ``"perfold"`` names no layout.

    Regression: Prevent per-fold titles from showing wrong or missing metrics without an
    error, and prevent a mistyped layout name from drawing the default layout.
    """
    result = replace(affine_cross_validation(), fold_metrics=())
    with pytest.raises(ValueError, match="one record per fold"):
        plot_cross_validation_predictions(result, panels="per-fold")
    figure = plot_cross_validation_predictions(result, panels="per-fold", show_metrics=False)
    assert [axis.get_title() for axis in figure.axes] == ["fold 1", "fold 2", "fold 3"]
    with pytest.raises(ValueError, match="panels must be one of 'pooled', 'per-fold'"):
        plot_cross_validation_predictions(result, panels="perfold")  # type: ignore[arg-type]


def test_section_selection_draws_only_the_selected_pairs() -> None:
    """Variables 3 and 1 with measure 2 give two panels in column order.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The panel order follows the columns, not the order of the selection. An index outside
    the columns is an input error.

    Regression: Prevent section selections from drawing unselected pairs, losing the column
    order, or silently ignoring an invalid index.
    """
    x = np.random.default_rng(1).uniform(-1.0, 1.0, (20, 3))
    model = LinearSurrogate().fit(x, np.column_stack((x[:, 0], x @ [1.0, 2.0, 3.0])))
    figure = plot_surrogate_sections(model, variable_indices=[2, 0], measure_indices=[1])
    try:
        assert [axis.get_xlabel() for axis in figure.axes] == ["$x_{1}$", "$x_{3}$"]
        assert figure.axes[0].get_ylabel() == "$f_{2}$"
        for axis, slope in zip(figure.axes, (1.0, 3.0), strict=True):
            line = axis.lines[0]
            assert_allclose(np.ptp(line.get_ydata()) / np.ptp(line.get_xdata()), slope)
    finally:
        plt.close(figure)
    with pytest.raises(ValueError, match="variable_indices"):
        plot_surrogate_sections(model, variable_indices=[3])


def test_three_dimensional_slices_show_the_limits_at_each_slice_height() -> None:
    """Slices at x3 = 0.25 and 0.75 of the sum field locate x1 + x2 = limit - x3.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two slabs split the unit range of the third coordinate at 0.5. The training design
    (0, 0, 0) belongs to the first slab and (1, 1, 1), on the upper box face, to the last.

    Regression: Prevent slices from contouring the wrong plane or assigning designs to the
    wrong slab.
    """
    (figure,) = plot_top_down_iteration_progress(
        single_iteration_result(3),
        interpolation_points=9,
        slices=2,
        training_options={"gid": "training"},
    )
    try:
        maps = figure.axes[1:]
        assert len(maps) == 2
        for axis, height in zip(maps, (0.25, 0.75), strict=True):
            contours = [
                item
                for item in axis.collections
                if isinstance(item, QuadContourSet) and not item.filled
            ]
            levels = sorted(float(item.levels[0]) for item in contours)
            assert levels == [level for level in (0.5, 1.5) if 0.0 <= level - height <= 2.0]
            for contour in contours:
                assert_sum_contour(contour, float(contour.levels[0]) - height)
        offsets = [
            next(item for item in axis.collections if item.get_gid() == "training").get_offsets()
            for axis in maps
        ]
        assert_allclose(offsets[0], [[0.0, 0.0]])
        assert_allclose(offsets[1], [[1.0, 1.0]])
    finally:
        plt.close(figure)


@dataclass(slots=True)
class ShiftedSumModel:
    """Predict the coordinate sum plus a shift as output 1 and twice the sum as output 2."""

    design_samples: FloatArray
    shift: float = 0.25

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the shifted sum and the doubled sum of every queried design.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            Two output columns: ``s + shift`` and ``2 s``, with ``s`` the coordinate sum.
        """
        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        return Prediction(np.column_stack((total + self.shift, 2.0 * total)))


def test_learning_history_measures_the_changed_share_against_the_final_model() -> None:
    """A final model shifted by 0.25 changes 25 % of the unit square for output 1.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Output 1 of the snapshots is the coordinate sum s with limits [0.5, 1.5]. The final
    model predicts s + 0.25, so the class changes where s lies in [0.25, 0.5) or in
    (1.25, 1.5]: strips of area 0.09375 and 0.15625. Output 2 does not change. Each
    round evaluated one design. The share is a Monte Carlo estimate; 20 000 points give a
    standard error below 0.3 percentage points.

    Regression: Prevent the history from comparing with the wrong reference, mixing outputs,
    or miscounting the evaluated designs.
    """
    result = multi_output_result(2)
    result = replace(result, model=ShiftedSumModel(result.design_samples))
    figure = plot_top_down_learning_history(result, evaluation_points=20_000)
    try:
        share_axis, count_axis = figure.axes
        first, second = share_axis.lines[:2]
        assert_allclose(first.get_ydata(), 25.0, atol=1.5)
        assert_allclose(second.get_ydata(), 0.0)
        heights = [patch.get_height() for patch in count_axis.patches if patch.get_height() > 0]
        assert heights == [1.0, 1.0, 1.0]
    finally:
        plt.close(figure)


@dataclass(slots=True)
class SecondCoordinateModel:
    """Predict the second design coordinate as the single measure."""

    design_samples: FloatArray

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the second coordinate of every queried design.

        Parameters
        ----------
        design_samples : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The second coordinate as one output column.
        """
        return Prediction(np.asarray(design_samples, dtype=float)[:, 1:2])


def test_three_dimensional_markers_behind_the_shaded_surface_are_tinted() -> None:
    """The training design behind the plane x2 = 0.5 is tinted; the one in front is not.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The camera (elevation 24, azimuth -55 degrees) lies on the side of small x2, so the
    lower-limit surface x2 = 0.5 hides the design (0.5, 0.9, 0.5) and not the design
    (0.5, 0.1, 0.5). A legend key shows the dimmed marks.

    Regression: Prevent the three-dimensional view from losing the depth cue or tinting
    markers in front of the surface.
    """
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
    """Two opaque limit surfaces and one size per selected design draw without error.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The surfaces x2 = 0.3 and x2 = 0.6 both hide the selected design (0.5, 0.9, 0.5) and
    neither hides (0.5, 0.1, 0.5). The hidden design is drawn once, with its own size.

    Regression: Prevent the depth redraw from removing a scatter twice when two surfaces
    are opaque, or from passing every per-mark size to the scatter of the hidden marks.
    """
    train = np.array([[0.5, 0.1, 0.5], [0.5, 0.9, 0.5]])
    model = SecondCoordinateModel(train)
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
        sizes = sorted(
            float(size)
            for item in figure.axes[0].collections
            if item.get_gid() == "selected"
            for size in np.atleast_1d(item.get_sizes())
        )
        # The front design keeps 60, the hidden design keeps 40; each is drawn once.
        assert sizes == [40.0, 60.0]
    finally:
        plt.close(figure)


def test_classifier_predicted_sides_are_filled_and_named() -> None:
    """The accepted fill lies where x + y >= 1, the hatched rejected fill below, both named.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The planar classifier scores x + y - 1, so a positive score (accepted) lies above the
    diagonal of the unit square. The legend keys draw nothing and keep the axes limits.

    Regression: Prevent the predicted sides from swapping, losing their names, or changing
    the view.
    """
    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    samples = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    artists = plot_classifier_decision_boundary_2d(
        axis, PlanarClassifier(), samples, resolution=11, show_predicted_sides=True
    )
    limits = (axis.get_xlim(), axis.get_ylim())
    accepted, rejected, hatch_layer = artists[1], artists[2], artists[3]
    vertices = np.concatenate([path.vertices for path in accepted.get_paths()])
    assert np.all(vertices.sum(axis=1) >= 1.0 - 1e-9)
    # The rejected side is filled below the diagonal and carries the hatch.
    rejected_vertices = np.concatenate([path.vertices for path in rejected.get_paths()])
    assert rejected_vertices.size
    assert np.all(rejected_vertices.sum(axis=1) <= 1.0 + 1e-9)
    hatched = np.concatenate([path.vertices for path in hatch_layer.get_paths()])
    assert np.all(hatched.sum(axis=1) <= 1.0 + 1e-9)
    assert list(hatch_layer.hatches) == ["//"]
    labels = axis.get_legend_handles_labels()[1]
    assert any(label.startswith("predicted accepted") for label in labels)
    assert any(label.startswith("predicted rejected") for label in labels)
    figure.legend()
    figure.canvas.draw()
    assert (axis.get_xlim(), axis.get_ylim()) == limits


def test_three_dimensional_classifier_keeps_the_caller_vertical_axis() -> None:
    """A caller camera with a vertical x2 axis keeps x2 vertical on the screen.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A step along x2 must move a point mostly upward on the screen after the call.

    Regression: Prevent the classifier view from resetting a caller's vertical axis.
    """
    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    axis.view_init(elev=20.0, azim=-60.0, vertical_axis="y")
    samples = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    plot_classifier_decision_boundary_3d(axis, PlanarClassifier(), samples, resolution=5)
    x, y, _ = proj3d.proj_transform(
        np.array([0.5, 0.5]), np.array([0.2, 0.8]), np.array([0.5, 0.5]), axis.get_proj()
    )
    assert y[1] - y[0] > abs(x[1] - x[0])


def test_measure_variable_matrix_plots_each_measure_against_each_variable() -> None:
    """Two measures and three variables give a two-by-three grid of the right pairs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Row ``i`` holds measure ``i`` and column ``j`` design variable ``j``; the panels are in
    row-major order. An unknown layout name is an input error.

    Regression: Prevent the compact layout from swapping axes or omitting pairs.
    """
    designs = np.arange(12.0).reshape(4, 3)
    measures = np.column_stack((designs[:, 0] ** 2, -designs[:, 2]))
    figure = plot_data_scatter_full(designs, measures, pairs="measure_variable")
    try:
        assert len(figure.axes) == 6
        for index, axis in enumerate(figure.axes):
            row, column = divmod(index, 3)
            (points,) = axis.collections
            expected = np.column_stack((designs[:, column], measures[:, row]))
            assert_allclose(points.get_offsets(), expected)
    finally:
        plt.close(figure)
    with pytest.raises(ValueError, match="pairs"):
        plot_data_scatter_full(designs, measures, pairs="diagonal")


def test_progress_map_without_violations_leaves_the_figure_corner_blank() -> None:
    """A map without observed violations draws no stray marker in the figure corner.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixture model keeps no measures, so no training design shows a violation cross.
    Matplotlib draws one marker at the figure corner for an unclipped scatter without
    points, so the empty cross scatter must keep the default clipping.

    Regression: Prevent a stray marker at the lower-left corner of progress maps and slices.
    """
    (figure,) = plot_top_down_iteration_progress(single_iteration_result(2), interpolation_points=5)
    try:
        figure.canvas.draw()
        pixels = np.asarray(figure.canvas.buffer_rgba())[-12:, :12, :3]
        assert np.all(pixels == 255)
    finally:
        plt.close(figure)


class SphereClassifier:
    """Score designs by 0.5 minus their squared distance from the origin (accepted inside)."""

    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        """Return ``0.5 - |x|^2`` per design.

        Parameters
        ----------
        design_samples : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            Positive inside the sphere of radius ``sqrt(0.5)``, negative outside.
        """
        return 0.5 - np.sum(np.asarray(design_samples) ** 2, axis=1)


def test_three_dimensional_classifier_markers_behind_the_surface_are_dimmed() -> None:
    """The design at the sphere center is drawn dimmed; a design in front stays plain.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The decision surface is a sphere of radius 0.71 around the origin. The camera
    (elevation 24, azimuth -55 degrees) sees the origin through the near half of the
    sphere, so the accepted design at the origin is hidden. The rejected design at
    0.95 times the camera direction lies outside the sphere, on the camera side. The
    returned artists keep every point; ``markevery`` selects the markers in front.

    Regression: Prevent the 3-D classifier view from drawing hidden designs as if they
    were in front of the decision surface, or from dropping points from the artists.
    """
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
    samples = np.vstack((np.zeros((1, 3)), 0.95 * camera, corners))
    labels = np.r_[True, np.zeros(9, dtype=bool)]
    plot_classifier_decision_boundary_3d(axis, SphereClassifier(), samples, resolution=15)
    accepted, rejected, _ = plot_classifier_training_data_3d(
        axis, SphereClassifier(), samples, labels, support_vectors=np.empty((0, 3))
    )
    assert_allclose(np.asarray(accepted.get_data_3d()).T, samples[:1])
    assert list(accepted.get_markevery()) == []
    assert 0 in list(rejected.get_markevery())
    dimmed = [line for line in axis.lines if line.get_label() == "_nolegend_"]
    assert any(0 in list(line.get_markevery()) for line in dimmed)


def test_classifier_slices_locate_the_boundary_at_each_slice_height() -> None:
    """Slices of the planar score at x3 = 0.25 and 0.75 cross at x1 + x2 = 1.25 and 0.75.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The planar classifier scores x1 + x2 + x3 - 1.5 on the unit cube. Two slabs put the
    slices at x3 = 0.25 and 0.75. The four corners with x3 = 0 lie in the first slab; the
    four with x3 = 1, on the upper end, lie in the last.

    Regression: Prevent classifier slices from contouring the wrong plane or assigning
    designs to the wrong slab.
    """
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    labels = corners.sum(axis=1) > 1.5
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
    """Four slices with ``max_columns=2`` fill two rows of two panels.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The panels of one row share their vertical position, so two rows give two distinct
    vertical positions with two panels each.

    Regression: Prevent the narrow-page layout option from being ignored.
    """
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
        rows = [axis.get_subplotspec().rowspan.start for axis in figure.axes]
        assert sorted(rows) == [0, 0, 1, 1]
    finally:
        plt.close(figure)


def test_classifier_slices_legend_lists_the_boundary_when_the_first_slice_has_none() -> None:
    """The legend names the boundary and the regions although the first slice is uniform.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The sphere score is positive inside radius 0.71. With six slabs on [-1, 1], the
    first slice lies at x3 = -0.83, outside the sphere, so it has no boundary. The
    legend collects its entries from all panels, and the uniform first slice still
    shows the grey region outside the training box.

    Regression: Prevent a slice figure from losing the boundary and region keys, or
    the grey "not predicted" region, when its first slice has no boundary crossing.
    """
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    samples = np.vstack((np.zeros((1, 3)), corners))
    labels = np.r_[True, np.zeros(8, dtype=bool)]
    figure = plot_classifier_slices(
        SphereClassifier(), samples, labels, slices=6, resolution=21, support_vectors=[]
    )
    try:
        labels_shown = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        assert any(text.startswith("decision boundary") for text in labels_shown)
        assert any(text.startswith("predicted rejected") for text in labels_shown)
        assert "not predicted (outside training)" in labels_shown
        first = figure.axes[0]
        assert not [item for item in first.collections if isinstance(item, QuadContourSet)]
        assert any(
            patch.get_transform().contains_branch(first.transAxes) for patch in first.patches
        )
    finally:
        plt.close(figure)
