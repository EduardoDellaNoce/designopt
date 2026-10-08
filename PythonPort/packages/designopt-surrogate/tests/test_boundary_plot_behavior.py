"""Test surrogate boundary plots and top-down learning progress.

Coordinate-sum models give formula-based line crossings and planar surfaces.
Compare public plot coordinates with those boundaries in one, two, and three free dimensions.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from _surrogate_plot_assertions import assert_surface_projects_to_polygon
from matplotlib.contour import QuadContourSet
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    plot_surrogate_boundary,
    plot_surrogate_sections,
    plot_top_down_iteration_progress,
)
from designopt.surrogate.models import Prediction
from designopt.surrogate.top_down import (
    CandidateMode,
    TopDownActiveLearningResult,
    TopDownIteration,
)


@dataclass(slots=True)
class LinearSurrogate:
    """Deterministic (reproducible for the same inputs) model whose single measure is the coordinate
    sum.
    """

    design_samples: FloatArray

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> LinearSurrogate:
        """Retain the supplied training designs.

        Parameters
        ----------
        design_samples : FloatArray
            Sample-major (one row per sample) training designs.
        measures : FloatArray
            Ignored training measures.

        Returns
        -------
        LinearSurrogate
            This model, refitted in place.
        """
        del measures
        self.design_samples = np.asarray(design_samples, dtype=float)
        return self

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return the coordinate sum of every queried design.

        Parameters
        ----------
        design_samples : FloatArray
            Sample-major (one row per sample) query designs.

        Returns
        -------
        Prediction
            Single-column mean predictions.
        """
        samples = np.asarray(design_samples, dtype=float)
        return Prediction(np.sum(samples, axis=1, keepdims=True))


@dataclass(slots=True)
class MultiOutputSurrogate:
    """Model with coordinate-sum responses scaled by each output index."""

    design_samples: FloatArray
    measures: FloatArray | None = None

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return scaled coordinate sums for every output."""

        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        columns = 2 if self.measures is None else self.measures.shape[1]
        return Prediction(
            np.column_stack(tuple(float(index + 1) * total for index in range(columns)))
        )


class SurrogateBoundaryPlotTest(unittest.TestCase):
    """The boundary plot supports fixed vertical coordinates and three-dimensional isosurfaces.

    An isosurface contains points with the same predicted response or decision score.
    """

    def setUp(self) -> None:
        """Remember figures owned by other callers before each test.

        unittest calls setUp before each test to prepare controlled inputs and record
        resources for later cleanup.
        """
        self.existing_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close every figure created by a test.

        unittest calls tearDown after each test to clean up resources, including after
        test failures.
        """
        for number in set(plt.get_fignums()) - self.existing_figures:
            plt.close(number)

    def test_one_dimensional_boundary_uses_the_requested_y_value(self) -> None:
        """Place the analytic crossing at x = 0.5 and the requested y = 2.5.

        The model predicts its input coordinate, so the response level is the root.
        """
        model = LinearSurrogate(np.array([[0.0], [1.0]]))
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.5, y_value=2.5)
        boundary = next(artist for artist in artists if hasattr(artist, "get_ydata"))
        horizontal = np.asarray(boundary.get_xdata(), dtype=float)
        vertical = np.asarray(boundary.get_ydata(), dtype=float)
        self.assertGreater(horizontal.size, 0)
        self.assertEqual(vertical.shape, horizontal.shape)
        np.testing.assert_allclose(horizontal, 0.5, atol=1e-12)
        np.testing.assert_allclose(vertical, 2.5, atol=1e-12)

    def test_one_dimensional_boundary_defaults_to_zero(self) -> None:
        """Place a nonempty analytic crossing at x = 0.5 and default y = 0.

        The model predicts its input coordinate, so the response level is the root.
        """
        model = LinearSurrogate(np.array([[0.0], [1.0]]))
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.5)
        boundary = next(artist for artist in artists if hasattr(artist, "get_ydata"))
        horizontal = np.asarray(boundary.get_xdata(), dtype=float)
        vertical = np.asarray(boundary.get_ydata(), dtype=float)
        self.assertGreater(horizontal.size, 0)
        self.assertEqual(vertical.shape, horizontal.shape)
        np.testing.assert_allclose(horizontal, 0.5, atol=1e-12)
        np.testing.assert_allclose(vertical, 0.0, atol=1e-12)

    def test_three_free_dimensions_preserve_unrestricted_and_fixed_planes(self) -> None:
        """Render the analytic sum plane with and without a fixed fourth coordinate.

        Fixing the fourth coordinate at 0.25 reduces the displayed coordinate sum
        from 1.5 to 1.25. Both planes must retain their extent and supplied style.
        """

        class FixedSliceSurrogate(LinearSurrogate):
            """Reject queries outside the caller's fixed quarter-unit slice."""

            def predict(self, design_samples: FloatArray) -> Prediction:
                """Evaluate the coordinate sum on the requested fixed slice."""
                np.testing.assert_allclose(design_samples[:, 3], 0.25, atol=1e-12)
                return super().predict(design_samples)

        for dimension, displayed_sum, resolution in ((3, 1.5, 6), (4, 1.25, 5)):
            with self.subTest(dimension=dimension):
                samples = np.array([np.zeros(dimension), np.ones(dimension)])
                model = LinearSurrogate(samples) if dimension == 3 else FixedSliceSurrogate(samples)
                figure = plt.figure()
                axes = figure.add_subplot(projection="3d")
                options = (
                    {}
                    if dimension == 3
                    else {"fixed_variables": np.array([np.nan, np.nan, np.nan, 0.25])}
                )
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
                self.assertTrue(surfaces)
                for surface in surfaces:
                    self.assertIs(surface.axes, axes)
                    colors = surface.get_facecolor()[:, :3]
                    self.assertGreater(colors.size, 0)
                    np.testing.assert_allclose(
                        colors, np.broadcast_to([1.0, 0.0, 0.0], colors.shape), atol=1e-12
                    )
                    self.assertEqual(np.asarray(surface.get_edgecolor()).size, 0)
                assert_surface_projects_to_polygon(surfaces, _sum_plane_corners(displayed_sum))

    def test_more_than_three_free_dimensions_are_rejected(self) -> None:
        """Four free variables exceed the supported plotting dimensions and raise an error."""

        model = LinearSurrogate(np.zeros((2, 4)))
        model.design_samples = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        figure = plt.figure()
        axes = figure.add_subplot(projection="3d")
        with self.assertRaises(ValueError):
            plot_surrogate_boundary(axes, model, 1.5, interpolation_points=3)


class TopDownProgressPlotTest(unittest.TestCase):
    """The top-down progress plot draws limit boundaries in two and three dimensions."""

    def setUp(self) -> None:
        """Remember figures owned by other callers before each test.

        unittest calls setUp before each test to prepare controlled inputs and record
        resources for later cleanup.
        """
        self.existing_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close every figure created by a test.

        unittest calls tearDown after each test to clean up resources, including after
        test failures.
        """
        for number in set(plt.get_fignums()) - self.existing_figures:
            plt.close(number)

    @staticmethod
    def _result(dimension: int) -> TopDownActiveLearningResult:
        """Build a minimal top-down result with one recorded iteration."""
        train = np.vstack((np.zeros(dimension), np.ones(dimension)))
        model = LinearSurrogate(train)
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

    @staticmethod
    def _multi_output_result(
        dimension: int,
    ) -> tuple[TopDownActiveLearningResult, tuple[MultiOutputSurrogate, ...]]:
        """Build a three-record, two-measure result with distinct analytic responses."""

        train = np.vstack((np.zeros(dimension), np.ones(dimension)))
        selected = np.full((1, dimension), 0.5)
        selected_total = np.sum(selected, axis=1)
        models = tuple(MultiOutputSurrogate(train) for _ in range(3))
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
        result = TopDownActiveLearningResult(
            model=models[-1],
            design_samples=train,
            measures=np.column_stack((train_total, 2.0 * train_total)),
            lower_limits=np.array([0.5, 0.8]),
            upper_limits=np.array([1.5, 2.5]),
            initial_rng_state={},
            iterations=iterations,
            design_space=Box(np.zeros(dimension), np.ones(dimension)),
        )
        return result, models

    def test_three_dimensional_progress_draws_both_limit_boundaries(self) -> None:
        """Finite lower and upper limits become two isosurface collections.

        An isosurface contains points with the same predicted response or decision
        score.
        """

        figures = plot_top_down_iteration_progress(
            self._result(3),
            isosurface_points=6,
            lower_boundary_options={"gid": "lower-limit"},
            upper_boundary_options={"gid": "upper-limit"},
        )
        surfaces = [
            item
            for figure in figures
            for axes in figure.axes
            for item in axes.collections
            if isinstance(item, Poly3DCollection)
        ]
        self.assertTrue(surfaces)
        self.assertTrue(all(np.all(np.isfinite(surface.get_facecolor())) for surface in surfaces))
        for role, level in (("lower-limit", 0.5), ("upper-limit", 1.5)):
            selected = [surface for surface in surfaces if surface.get_gid() == role]
            self.assertTrue(selected)
            assert_surface_projects_to_polygon(selected, _sum_plane_corners(level))

    def test_three_dimensional_boundary_options_are_honored(self) -> None:
        """Lower/upper boundary options reach the three-dimensional collections."""

        figures = plot_top_down_iteration_progress(
            self._result(3),
            isosurface_points=6,
            lower_boundary_options={"alpha": 0.75},
        )
        surfaces = [
            item
            for figure in figures
            for axes in figure.axes
            for item in axes.collections
            if isinstance(item, Poly3DCollection)
        ]
        self.assertTrue(
            any(
                np.isclose(float(surface.get_alpha()), 0.75, rtol=0.0, atol=1e-12)
                for surface in surfaces
            )
        )

    def test_two_dimensional_progress_still_draws_contours(self) -> None:
        """The two-dimensional branch keeps its limit contours."""

        figures = plot_top_down_iteration_progress(self._result(2), interpolation_points=8)
        contours = [
            artist
            for figure in figures
            for axis in figure.axes
            for artist in axis.collections
            if isinstance(artist, QuadContourSet)
        ]
        for level in (0.5, 1.5):
            selected = [contour for contour in contours if np.allclose(contour.levels, [level])]
            self.assertTrue(selected)
            for contour in selected:
                _assert_sum_contour(contour, level)

    def test_progress_plot_renders_multi_output_histories(self) -> None:
        """Distinct response limits retain each output's own formula-based boundaries."""

        for dimension in (2, 3):
            with self.subTest(dimension=dimension):
                result, _models = self._multi_output_result(dimension)
                figures = plot_top_down_iteration_progress(
                    result,
                    interpolation_points=6,
                    isosurface_points=5,
                    lower_boundary_options={"gid": "lower-limit"},
                    upper_boundary_options={"gid": "upper-limit"},
                )
                if dimension == 2:
                    contours = [
                        artist
                        for figure in figures
                        for axis in figure.axes
                        for artist in axis.collections
                        if isinstance(artist, QuadContourSet)
                    ]
                    for response_level, coordinate_sum in (
                        (0.5, 0.5),
                        (1.5, 1.5),
                        (0.8, 0.4),
                        (2.5, 1.25),
                    ):
                        selected = [
                            contour
                            for contour in contours
                            if np.allclose(contour.levels, [response_level])
                        ]
                        self.assertTrue(selected)
                        for contour in selected:
                            _assert_sum_contour(contour, coordinate_sum)
                else:
                    observed_pairs = set()
                    for figure in figures:
                        lower = [
                            artist
                            for axis in figure.axes
                            for artist in axis.collections
                            if isinstance(artist, Poly3DCollection)
                            and artist.get_gid() == "lower-limit"
                        ]
                        upper = [
                            artist
                            for axis in figure.axes
                            for artist in axis.collections
                            if isinstance(artist, Poly3DCollection)
                            and artist.get_gid() == "upper-limit"
                        ]
                        self.assertTrue(lower)
                        self.assertTrue(upper)
                        for lower_sum, upper_sum in ((0.5, 1.5), (0.4, 1.25)):
                            try:
                                assert_surface_projects_to_polygon(
                                    lower, _sum_plane_corners(lower_sum)
                                )
                                assert_surface_projects_to_polygon(
                                    upper, _sum_plane_corners(upper_sum)
                                )
                            except AssertionError:
                                continue
                            observed_pairs.add((lower_sum, upper_sum))
                            break
                        else:
                            self.fail("a response figure lost its paired analytic boundaries")
                    self.assertTrue({(0.5, 1.5), (0.4, 1.25)} <= observed_pairs)

    def test_section_plot_renders_analytic_output_values(self) -> None:
        """Section lines retain the formula-based model output relationship."""

        train = np.array([[0.0, 0.0], [1.0, 1.0]])
        total = np.sum(train, axis=1)
        measures = np.column_stack((total, 2.0 * total, 3.0 * total))
        model = MultiOutputSurrogate(train, measures)
        figure = plot_surrogate_sections(
            model,
            interpolation_points=5,
            line_options={"gid": "predicted-section"},
        )
        lines = [
            line
            for axis in figure.axes
            for line in axis.lines
            if line.get_gid() == "predicted-section"
        ]
        self.assertTrue(lines)
        self.assertTrue(
            any(
                np.allclose(line.get_ydata(), 3.0 * (line.get_xdata() + 0.5), atol=1e-10)
                and np.ptp(line.get_xdata()) > 0.5
                for line in lines
            )
        )

    def test_isosurface_points_are_validated(self) -> None:
        """A degenerate isosurface grid is rejected before any prediction.

        An isosurface contains points with the same predicted response or decision
        score.
        """

        with self.assertRaises(ValueError):
            plot_top_down_iteration_progress(self._result(3), isosurface_points=1)


def _sum_plane_corners(level: float) -> np.ndarray:
    """Return manually specified cube intersections for the controlled sum planes."""
    corners = {
        0.4: [[0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]],
        0.5: [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        1.25: [[1, 0.25, 0], [0.25, 1, 0], [0, 1, 0.25], [0, 0.25, 1], [0.25, 0, 1], [1, 0, 0.25]],
        1.5: [[1, 0.5, 0], [0.5, 1, 0], [0, 1, 0.5], [0, 0.5, 1], [0.5, 0, 1], [1, 0, 0.5]],
    }
    return np.asarray(corners[level], dtype=float)


def _assert_sum_contour(contour: QuadContourSet, coordinate_sum: float) -> None:
    """Require a nondegenerate formula-based contour and both domain endpoints."""
    vertices = np.concatenate([path.vertices for path in contour.get_paths()])
    assert vertices.size
    np.testing.assert_allclose(vertices.sum(axis=1), coordinate_sum, atol=1e-10)
    expected_extent = [max(0.0, coordinate_sum - 1.0), min(1.0, coordinate_sum)]
    np.testing.assert_allclose(
        [vertices[:, 0].min(), vertices[:, 0].max()], expected_extent, atol=1e-10
    )


if __name__ == "__main__":
    unittest.main()
