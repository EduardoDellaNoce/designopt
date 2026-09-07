"""Tests for the surrogate boundary and top-down progress plot surface.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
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
    """Deterministic model whose single measure is the coordinate sum."""

    design_samples: FloatArray

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> LinearSurrogate:
        """Retain the supplied training designs.

        Parameters
        ----------
        design_samples : FloatArray
            Sample-major training designs.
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
            Sample-major query designs.

        Returns
        -------
        Prediction
            Single-column mean predictions.
        """
        samples = np.asarray(design_samples, dtype=float)
        return Prediction(np.sum(samples, axis=1, keepdims=True))


@dataclass(slots=True)
class CountingMultiOutputSurrogate:
    """Two-output model retaining the number of full-grid prediction calls."""

    design_samples: FloatArray
    measures: FloatArray | None = None
    prediction_calls: int = 0

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return scaled coordinate sums for every output and record the call."""

        self.prediction_calls += 1
        total = np.sum(np.asarray(design_samples, dtype=float), axis=1)
        columns = 2 if self.measures is None else self.measures.shape[1]
        return Prediction(
            np.column_stack(tuple(float(index + 1) * total for index in range(columns)))
        )


class SurrogateBoundaryPlotTest(unittest.TestCase):
    """The boundary plot exposes the ``y_value`` and isosurface branches."""

    def setUp(self) -> None:
        """Remember figures owned by other callers before each test."""
        self.existing_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close every figure created by a test."""
        for number in set(plt.get_fignums()) - self.existing_figures:
            plt.close(number)

    def test_one_dimensional_boundary_uses_the_requested_y_value(self) -> None:
        """Crossing markers sit at ``y_value`` rather than at a hardcoded zero."""

        model = LinearSurrogate(np.array([[0.0], [1.0]]))
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.5, y_value=2.5)
        boundary = next(artist for artist in artists if hasattr(artist, "get_ydata"))
        vertical = np.asarray(boundary.get_ydata(), dtype=float)
        self.assertTrue(vertical.size > 0)
        np.testing.assert_allclose(vertical, 2.5)

    def test_one_dimensional_boundary_defaults_to_zero(self) -> None:
        """The default vertical coordinate of a one-dimensional boundary is zero."""

        model = LinearSurrogate(np.array([[0.0], [1.0]]))
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.5)
        boundary = next(artist for artist in artists if hasattr(artist, "get_ydata"))
        np.testing.assert_allclose(np.asarray(boundary.get_ydata(), dtype=float), 0.0)

    def test_three_free_dimensions_create_an_isosurface(self) -> None:
        """Three free variables produce a marching-tetrahedra surface collection."""

        model = LinearSurrogate(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
        figure = plt.figure()
        axes = figure.add_subplot(projection="3d")
        artists = plot_surrogate_boundary(
            axes,
            model,
            1.5,
            interpolation_points=6,
            facecolor="red",
            edgecolor="none",
        )
        surface = next(artist for artist in artists if isinstance(artist, Poly3DCollection))
        self.assertIn(surface, axes.collections)
        figure.canvas.draw()
        self.assertTrue(surface.get_paths())

    def test_three_free_dimensions_respect_fixed_variables(self) -> None:
        """A four-variable model is reduced to three free dimensions."""

        model = LinearSurrogate(np.zeros((2, 4)))
        model.design_samples = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        figure = plt.figure()
        axes = figure.add_subplot(projection="3d")
        artists = plot_surrogate_boundary(
            axes,
            model,
            1.5,
            fixed_variables=np.array([np.nan, np.nan, np.nan, 0.25]),
            interpolation_points=5,
        )
        self.assertTrue(any(isinstance(artist, Poly3DCollection) for artist in artists))

    def test_more_than_three_free_dimensions_are_rejected(self) -> None:
        """Four free variables raise an unsupported-dimension error."""

        model = LinearSurrogate(np.zeros((2, 4)))
        model.design_samples = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        figure = plt.figure()
        axes = figure.add_subplot(projection="3d")
        with self.assertRaises(ValueError):
            plot_surrogate_boundary(axes, model, 1.5, interpolation_points=3)


class TopDownProgressPlotTest(unittest.TestCase):
    """The top-down progress plot draws limit boundaries in two and three dimensions."""

    def setUp(self) -> None:
        """Remember figures owned by other callers before each test."""
        self.existing_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close every figure created by a test."""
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
    ) -> tuple[TopDownActiveLearningResult, tuple[CountingMultiOutputSurrogate, ...]]:
        """Build a three-record, two-measure result with prediction counters."""

        train = np.vstack((np.zeros(dimension), np.ones(dimension)))
        selected = np.full((1, dimension), 0.5)
        selected_total = np.sum(selected, axis=1)
        models = tuple(CountingMultiOutputSurrogate(train) for _ in range(3))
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
            lower_limits=np.array([0.5, 1.0]),
            upper_limits=np.array([1.5, 3.0]),
            initial_rng_state={},
            iterations=iterations,
            design_space=Box(np.zeros(dimension), np.ones(dimension)),
        )
        return result, models

    def test_three_dimensional_progress_draws_both_limit_boundaries(self) -> None:
        """Finite lower and upper limits become two isosurface collections."""

        figures = plot_top_down_iteration_progress(self._result(3), isosurface_points=6)
        surfaces = [
            item
            for figure in figures
            for axes in figure.axes
            for item in axes.collections
            if isinstance(item, Poly3DCollection)
        ]
        self.assertTrue(surfaces)
        self.assertTrue(all(np.all(np.isfinite(surface.get_facecolor())) for surface in surfaces))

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
        self.assertTrue(any(float(surface.get_alpha()) == 0.75 for surface in surfaces))

    def test_two_dimensional_progress_still_draws_contours(self) -> None:
        """The two-dimensional branch keeps its limit contours."""

        figures = plot_top_down_iteration_progress(self._result(2), interpolation_points=8)
        self.assertTrue(any(axis.collections for figure in figures for axis in figure.axes))

    def test_progress_plot_renders_multi_output_histories(self) -> None:
        """Multi-output histories render nonempty boundary graphics."""

        for dimension in (2, 3):
            with self.subTest(dimension=dimension):
                result, _models = self._multi_output_result(dimension)
                figures = plot_top_down_iteration_progress(
                    result,
                    interpolation_points=6,
                    isosurface_points=5,
                )
                self.assertTrue(any(axis.collections for figure in figures for axis in figure.axes))

    def test_section_plot_renders_analytic_output_values(self) -> None:
        """Section lines retain the analytic model output relationship."""

        train = np.array([[0.0, 0.0], [1.0, 1.0]])
        total = np.sum(train, axis=1)
        measures = np.column_stack((total, 2.0 * total, 3.0 * total))
        model = CountingMultiOutputSurrogate(train, measures)
        figure = plot_surrogate_sections(model, interpolation_points=5)
        lines = [line for axis in figure.axes for line in axis.lines]
        self.assertTrue(lines)
        self.assertTrue(
            any(
                np.allclose(line.get_ydata(), 3.0 * (line.get_xdata() + 0.5), atol=1e-10)
                for line in lines
            )
        )

    def test_isosurface_points_are_validated(self) -> None:
        """A degenerate isosurface grid is rejected before any prediction."""

        with self.assertRaises(ValueError):
            plot_top_down_iteration_progress(self._result(3), isosurface_points=1)


if __name__ == "__main__":
    unittest.main()
