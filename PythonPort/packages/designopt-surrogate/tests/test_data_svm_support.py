"""Tests for optional workbook ingestion and classifier boundary plots.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
import unittest
from collections.abc import Iterable, Sequence
from types import ModuleType
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from _surrogate_plot_assertions import assert_surface_projects_to_polygon
from matplotlib.collections import Collection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.testing import assert_allclose

from designopt.core.io import WorkbookReadLimits, read_workbook_model_data
from designopt.surrogate import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
    plot_classifier_training_data_2d,
    plot_classifier_training_data_3d,
)


class _FakeWorksheet:
    def __init__(self, rows: Sequence[Sequence[object]]) -> None:
        self._rows = rows

    def iter_rows(self, *, values_only: bool) -> Iterable[Sequence[object]]:
        if not values_only:
            raise AssertionError("the loader must request scalar values")
        return iter(self._rows)


class _FakeWorkbook:
    def __init__(self, worksheets: Sequence[_FakeWorksheet]) -> None:
        self.worksheets = worksheets
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _openpyxl_module(workbook: _FakeWorkbook) -> ModuleType:
    module = ModuleType("openpyxl")

    def load_workbook(**options: object) -> _FakeWorkbook:
        self_options = options
        if not self_options.get("read_only") or not self_options.get("data_only"):
            raise AssertionError("the loader must request read-only cached values")
        return workbook

    module.__dict__["load_workbook"] = load_workbook
    return module


class _PlanarClassifier:
    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        return np.sum(design_samples, axis=1) - design_samples.shape[1] / 2.0


class WorkbookDataTests(unittest.TestCase):
    """Exercise one/two-sheet selection and columnwise conversion."""

    def test_one_sheet_uses_zero_based_quantity_columns(self) -> None:
        workbook = _FakeWorkbook(
            [_FakeWorksheet((("A", "B", "C"), (1, "3", True), (2, "bad", False)))]
        )
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=(1,))
        assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
        assert_allclose(data.measure_samples[0], [3.0])
        self.assertTrue(np.isnan(data.measure_samples[1, 0]))
        self.assertEqual(data.design_variable_names, ("A", "C"))
        self.assertEqual(data.measure_names, ("B",))
        self.assertTrue(workbook.closed)

    def test_two_sheets_are_design_then_measure(self) -> None:
        workbook = _FakeWorkbook(
            [
                _FakeWorksheet((("x", "y"), (1, 2), (3, 4))),
                _FakeWorksheet((("response",), (5,), (6,))),
            ]
        )
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True)
        assert_allclose(data.design_samples, [[1, 2], [3, 4]])
        assert_allclose(data.measure_samples, [[5], [6]])
        self.assertEqual(data.design_variable_names, ("x", "y"))
        self.assertEqual(data.measure_names, ("response",))

    def test_quantity_columns_preserve_requested_order(self) -> None:
        workbook = _FakeWorkbook([_FakeWorksheet((("A", "B", "C"), (1, 2, 3), (4, 5, 6)))])
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=(2, 0))
        assert_allclose(data.design_samples, [[2], [5]])
        assert_allclose(data.measure_samples, [[3, 1], [6, 4]])
        self.assertEqual(data.design_variable_names, ("B",))
        self.assertEqual(data.measure_names, ("C", "A"))

    def test_scalar_quantity_column_and_heterogeneous_cells_are_supported(self) -> None:
        """A scalar column selects one measure and conversion remains columnwise."""

        workbook = _FakeWorkbook(
            [_FakeWorksheet((("A", "B", "C"), (1, "3", True), (2, "bad", False)))]
        )
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=1)
        assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
        assert_allclose(data.measure_samples[0], [3.0])
        self.assertTrue(np.isnan(data.measure_samples[1, 0]))

    def test_quantity_validation_precedes_workbook_access(self) -> None:
        """Invalid selectors fail before attempting to open the workbook."""
        module = ModuleType("openpyxl")

        def forbidden_workbook(**options: object) -> object:
            """Fail if quantity validation reaches the expensive file reader."""
            raise AssertionError("invalid quantity selector reached workbook access")

        module.__dict__["load_workbook"] = forbidden_workbook
        with patch.dict(sys.modules, {"openpyxl": module}):
            for value in (-1, 1.5, np.nan, np.inf, 1 + 1j, "1", (1, 1)):
                with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                    read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=value)  # type: ignore[arg-type]

    def test_out_of_range_quantity_column_is_rejected_and_workbook_closed(self) -> None:
        """Workbook-dependent shape validation retains resource cleanup."""

        workbook = _FakeWorkbook([_FakeWorksheet((("A", "B"), (1, 2)))])
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}), self.assertRaises(ValueError):
            read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=2)
        self.assertTrue(workbook.closed)

    def test_three_sheets_are_rejected_and_closed(self) -> None:
        workbook = _FakeWorkbook([_FakeWorksheet(()) for _ in range(3)])
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}), self.assertRaises(ValueError):
            read_workbook_model_data("unused.xlsx", has_header=True)
        self.assertTrue(workbook.closed)

    def test_workbook_resource_limits_bound_materialization(self) -> None:
        """Rows, columns, cells, and text are checked before large arrays are built."""

        workbook = _FakeWorkbook([_FakeWorksheet((("A",), (1,), (2,)))])
        module = _openpyxl_module(workbook)
        with (
            patch.dict(sys.modules, {"openpyxl": module}),
            self.assertRaisesRegex(ValueError, "2-row limit"),
        ):
            read_workbook_model_data(
                "unused.xlsx",
                has_header=True,
                limits=WorkbookReadLimits(maximum_rows=2),
            )
        self.assertTrue(workbook.closed)

        text_workbook = _FakeWorkbook([_FakeWorksheet((("A",), ("12345",)))])
        module = _openpyxl_module(text_workbook)
        with (
            patch.dict(sys.modules, {"openpyxl": module}),
            self.assertRaisesRegex(ValueError, "5 characters"),
        ):
            read_workbook_model_data(
                "unused.xlsx",
                has_header=True,
                limits=WorkbookReadLimits(maximum_cell_text_length=4),
            )
        self.assertTrue(text_workbook.closed)


class ClassifierPlotTests(unittest.TestCase):
    """Exercise protocol-only two- and three-dimensional boundaries."""

    def test_two_dimensional_boundary_returns_configured_artists(self) -> None:
        """Caller style reaches the analytically correct unit-sum contour."""
        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        artists = plot_classifier_decision_boundary_2d(
            axes,
            _PlanarClassifier(),
            [[0.0, 0.0], [1.0, 1.0]],
            resolution=31,
            colors=[(0.2, 0.4, 0.6)],
            linewidths=2.0,
        )
        self.assertGreaterEqual(len(artists), 1)
        self.assertTrue(all(isinstance(artist, Collection) for artist in artists))
        for artist in artists:
            vertices = np.concatenate([path.vertices for path in artist.get_paths()])
            self.assertGreater(np.ptp(vertices[:, 0]), 0.9)
            assert_allclose(vertices.sum(axis=1), 1.0, atol=1e-10)
            assert_allclose(artist.get_edgecolor(), [[0.2, 0.4, 0.6, 1.0]], atol=1e-12)
            assert_allclose(artist.get_linewidths(), 2.0, atol=1e-12)

    def test_three_dimensional_boundary_returns_surface_collection(self) -> None:
        """A styled surface retains its unit-cube sum plane on borrowed axes."""
        figure = plt.figure()
        self.addCleanup(plt.close, figure)
        axes = figure.add_subplot(projection="3d")
        axes.view_init(elev=11.0, azim=23.0)
        surface = plot_classifier_decision_boundary_3d(
            axes,
            _PlanarClassifier(),
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            resolution=9,
            facecolor=(0.3, 0.5, 0.7),
            alpha=0.25,
            edgecolor="none",
        )
        self.assertIsInstance(surface, Poly3DCollection)
        self.assertIn(surface, axes.collections)
        figure.canvas.draw()
        self.assertGreater(len(surface.get_paths()), 0)
        assert_allclose(
            surface.get_facecolor(),
            np.broadcast_to([0.3, 0.5, 0.7, 0.25], surface.get_facecolor().shape),
            atol=1e-12,
        )
        assert_surface_projects_to_polygon(
            surface,
            np.array(
                [
                    [1, 0.5, 0],
                    [0.5, 1, 0],
                    [0, 1, 0.5],
                    [0, 0.5, 1],
                    [0.5, 0, 1],
                    [1, 0, 0.5],
                ]
            ),
        )

    def test_bad_score_shape_is_rejected(self) -> None:

        class BadClassifier:
            def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
                return np.ones((design_samples.shape[0] - 1, 1))

        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        with self.assertRaises(ValueError):
            plot_classifier_decision_boundary_2d(
                axes, BadClassifier(), [[0.0, 0.0], [1.0, 1.0]], resolution=5
            )

    def test_training_points_and_support_vectors_plot_in_two_and_three_dimensions(
        self,
    ) -> None:
        """The SVM training-data routes keep labels and support points distinct."""

        samples_2d = np.array([[0.0, 0.0], [1.0, 1.0], [0.4, 0.6]])
        labels = np.array([False, True, True])
        figure_2d, axes_2d = plt.subplots()
        self.addCleanup(plt.close, figure_2d)
        artists_2d = plot_classifier_training_data_2d(
            axes_2d,
            _PlanarClassifier(),
            samples_2d,
            labels,
            support_vectors=samples_2d[[2]],
        )
        for artist, expected in zip(
            artists_2d, ([[1.0, 1.0], [0.4, 0.6]], [[0.0, 0.0]], [[0.4, 0.6]]), strict=True
        ):
            assert_allclose(np.column_stack(artist.get_data()), expected, atol=1e-12)

        samples_3d = np.column_stack((samples_2d, [0.0, 1.0, 0.5]))
        figure = plt.figure()
        self.addCleanup(plt.close, figure)
        axes_3d = figure.add_subplot(projection="3d")
        artists_3d = plot_classifier_training_data_3d(
            axes_3d,
            _PlanarClassifier(),
            samples_3d,
            labels,
            support_vectors=samples_3d[[2]],
        )
        for artist, expected in zip(
            artists_3d,
            ([[1.0, 1.0, 1.0], [0.4, 0.6, 0.5]], [[0.0, 0.0, 0.0]], [[0.4, 0.6, 0.5]]),
            strict=True,
        ):
            assert_allclose(np.column_stack(artist.get_data_3d()), expected, atol=1e-12)

    def test_training_plot_option_precedence_and_support_coordinates(self) -> None:
        """Per-series styles override overall styles without moving support vectors."""

        samples = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
        labels = np.array([False, True, True])
        support = np.array([[10.0, 20.0], [12.0, 23.0]])
        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        true_artist, false_artist, support_artist = plot_classifier_training_data_2d(
            axes,
            _PlanarClassifier(),
            samples,
            labels,
            support_vectors=support,
            overall_options={"marker": "x"},
            true_options={"color": (0.25, 0.5, 0.75)},
            support_options={"markersize": 9},
        )
        assert_allclose(true_artist.get_xdata(), [1.0, 3.0])
        assert_allclose(false_artist.get_xdata(), [0.0])
        assert_allclose(support_artist.get_xdata(), [10.0, 12.0])
        assert_allclose(support_artist.get_ydata(), [20.0, 23.0])
        self.assertEqual(true_artist.get_marker(), "x")
        assert_allclose(true_artist.get_color(), [0.25, 0.5, 0.75])
        self.assertEqual(support_artist.get_markersize(), 9)


if __name__ == "__main__":
    unittest.main()
