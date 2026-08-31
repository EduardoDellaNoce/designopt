"""Tests for the single-run metric figure sets and their save hooks.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designopt.sso import plot_box_metrics, plot_component_metrics
from designopt.sso.models import BoxRunMetrics, ComponentRunMetrics, OptimizationPhase

_BOX_VIEWS = (
    "TotalMeasure",
    "TotalMeasureNormalized",
    "GrowthRate",
    "NumberLabelSamplePoints",
    "TotalMeasureRelativeRatio",
    "NormalizedMeasureSample",
    "TotalEvaluationsPurityNormalizedMeasure",
    "TotalTimeElapsed",
)

_COMPONENT_VIEWS = (
    "TotalMeasure",
    "TotalMeasureNormalized",
    "ComponentMeasures",
    "GrowthRate",
    "NumberLabelSamplePoints",
    "TotalMeasureRelativeRatio",
    "NormalizedMeasureSample",
    "TotalEvaluationsPurityNormalizedMeasure",
    "PaddingRatio",
    "TotalTimeElapsed",
)

_FULL_BOX_VIEWS = (
    "TotalMeasure",
    "TotalMeasureNormalized",
    "IntervalSizeNormalized",
    "GrowthRate",
    "NumberLabelSamplePoints",
    "TotalMeasureRelativeRatio",
    "NormalizedMeasureSample",
    "TotalEvaluationsPurityNormalizedMeasure",
    "TimeElapsed",
    "TotalTimeElapsed",
)

_FULL_COMPONENT_VIEWS = (
    "TotalMeasure",
    "TotalMeasureNormalized",
    "ComponentMeasures",
    "GrowthRate",
    "NumberLabelSamplePoints",
    "TotalMeasureRelativeRatio",
    "NormalizedMeasureSample",
    "TotalEvaluationsPurityNormalizedMeasure",
    "PaddingRatio",
    "TimeElapsed",
    "TotalTimeElapsed",
)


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
    """Build a box metric record carrying every optional series."""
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
    """Build a component metric record carrying every optional series."""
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


class BoxMetricFigureSetTest(unittest.TestCase):
    """``plot_box_metrics`` draws each metric view in a separate figure."""

    def tearDown(self) -> None:
        """Close every figure created by a test."""
        plt.close("all")

    def test_one_figure_is_created_per_available_view(self) -> None:
        """Every view backed by the core metric fields becomes its own figure."""

        figures = plot_box_metrics(_box_metrics())
        self.assertEqual(len(figures), len(_BOX_VIEWS))
        for figure in figures:
            self.assertIsInstance(figure, Figure)
            self.assertTrue(any(axis.lines for axis in figure.axes))

    def test_full_metrics_produce_every_view(self) -> None:
        """Fully populated metrics produce all ten box figures."""

        with tempfile.TemporaryDirectory() as folder:
            figures = plot_box_metrics(_full_box_metrics(), save_folder=folder)
            names = sorted(item.name for item in Path(folder).iterdir())
        self.assertEqual(len(figures), len(_FULL_BOX_VIEWS))
        self.assertEqual(names, sorted(f"{view}.png" for view in _FULL_BOX_VIEWS))

    def test_views_are_saved_under_their_view_names(self) -> None:
        """``save_folder`` writes one file per view, named after the view."""

        with tempfile.TemporaryDirectory() as folder:
            plot_box_metrics(_box_metrics(), save_folder=folder)
            names = sorted(item.name for item in Path(folder).iterdir())
        self.assertEqual(names, sorted(f"{view}.png" for view in _BOX_VIEWS))

    def test_save_options_formats_writes_one_file_per_requested_format(self) -> None:
        """A ``formats`` entry in ``save_options`` saves multiple files per view."""

        with tempfile.TemporaryDirectory() as folder:
            plot_box_metrics(
                _box_metrics(),
                save_folder=folder,
                save_options={"formats": ("png", "svg")},
            )
            names = sorted(item.name for item in Path(folder).iterdir())
        expected = sorted(f"{view}.{suffix}" for view in _BOX_VIEWS for suffix in ("png", "svg"))
        self.assertEqual(names, expected)

    def test_close_after_saving_closes_every_figure(self) -> None:
        """Saved figures are closed when ``close_after_saving`` is true."""

        with tempfile.TemporaryDirectory() as folder:
            figures = plot_box_metrics(
                _box_metrics(),
                save_folder=folder,
                close_after_saving=True,
                save_options={"dpi": 50},
            )
        self.assertTrue(all(not plt.fignum_exists(figure.number) for figure in figures))

    def test_figure_formatter_is_applied_to_every_figure(self) -> None:
        """The formatter hook sees each figure exactly once before saving."""

        seen: list[Figure] = []
        figures = plot_box_metrics(_box_metrics(), figure_formatter=seen.append)
        self.assertEqual({id(item) for item in seen}, {id(item) for item in figures})

    def test_line_options_reach_the_plotted_series(self) -> None:
        """``line_options`` still styles every plotted metric series."""

        figures = plot_box_metrics(_box_metrics(), line_options={"linewidth": 3.0})
        lines = figures[0].axes[0].get_lines()
        self.assertTrue(any(line.get_linewidth() == 3.0 for line in lines))

    def test_total_measure_view_plots_before_and_after_trimming(self) -> None:
        """The measure view carries the before-trim and after-trim series plus the phase marker."""

        figures = plot_box_metrics(_box_metrics())
        axis = figures[0].axes[0]
        labels = [line.get_label() for line in axis.get_lines()]
        self.assertIn("before trimming operation", labels)
        self.assertIn("after trimming operation", labels)
        self.assertTrue(
            any(
                np.ptp(np.asarray(line.get_xdata(), dtype=float)) == 0.0
                for line in axis.get_lines()
            )
        )

    def test_interval_view_plots_one_series_per_design_variable(self) -> None:
        """The interval-size view keeps a pre/post-trim series per design variable."""

        figures = plot_box_metrics(_full_box_metrics())
        axis = figures[_FULL_BOX_VIEWS.index("IntervalSizeNormalized")].axes[0]
        labels = [line.get_label() for line in axis.get_lines()]
        self.assertIn("design variable 1 before trimming", labels)
        self.assertIn("design variable 2 after trimming", labels)

    def test_requirement_space_runs_label_acceptable_and_useful_sample_counts(self) -> None:
        """Requirement-space runs label acceptable and useful sample counts."""

        figures = plot_box_metrics(_full_box_metrics())
        axis = figures[_FULL_BOX_VIEWS.index("NumberLabelSamplePoints")].axes[0]
        labels = [line.get_label() for line in axis.get_lines()]
        self.assertIn("number of acceptable & useful samples", labels)
        self.assertIn("number of acceptable samples", labels)
        self.assertIn("number of useful samples", labels)
        self.assertIn("sample size", labels)

    def test_time_breakdown_view_plots_every_recorded_stage(self) -> None:
        """Per-stage elapsed times become the ``TimeElapsed`` view."""

        figures = plot_box_metrics(_full_box_metrics())
        axis = figures[_FULL_BOX_VIEWS.index("TimeElapsed")].axes[0]
        labels = [line.get_label() for line in axis.get_lines()]
        self.assertEqual(labels, ["grow", "trim", "iteration"])


class ComponentMetricFigureSetTest(unittest.TestCase):
    """``plot_component_metrics`` draws each metric view in a separate figure."""

    def tearDown(self) -> None:
        """Close every figure created by a test."""
        plt.close("all")

    def test_one_figure_is_created_per_available_view(self) -> None:
        """Every view backed by the core metric fields becomes its own figure."""

        figures = plot_component_metrics(_component_metrics())
        self.assertEqual(len(figures), len(_COMPONENT_VIEWS))
        for figure in figures:
            self.assertTrue(any(axis.lines for axis in figure.axes))

    def test_full_metrics_produce_every_view(self) -> None:
        """Fully populated metrics produce all eleven component figures."""

        with tempfile.TemporaryDirectory() as folder:
            figures = plot_component_metrics(_full_component_metrics(), save_folder=folder)
            names = sorted(item.name for item in Path(folder).iterdir())
        self.assertEqual(len(figures), len(_FULL_COMPONENT_VIEWS))
        self.assertEqual(names, sorted(f"{view}.png" for view in _FULL_COMPONENT_VIEWS))

    def test_views_are_saved_under_their_view_names(self) -> None:
        """``save_folder`` writes one file per view, named after the view."""

        with tempfile.TemporaryDirectory() as folder:
            plot_component_metrics(_component_metrics(), save_folder=folder)
            names = sorted(item.name for item in Path(folder).iterdir())
        self.assertEqual(names, sorted(f"{view}.png" for view in _COMPONENT_VIEWS))

    def test_component_measure_view_plots_one_series_per_component(self) -> None:
        """The component-measure view keeps every component's pre/post-trim series."""

        figures = plot_component_metrics(_component_metrics())
        axis = figures[_COMPONENT_VIEWS.index("ComponentMeasures")].axes[0]
        labels = [line.get_label() for line in axis.get_lines()]
        self.assertIn("component 1 before trimming", labels)
        self.assertIn("component 2 after trimming", labels)

    def test_component_measure_view_prefers_normalized_series(self) -> None:
        """Normalized component measures take precedence over raw measures."""

        figures = plot_component_metrics(_full_component_metrics())
        axis = figures[_FULL_COMPONENT_VIEWS.index("ComponentMeasures")].axes[0]
        self.assertEqual(axis.get_ylabel(), "normalized component measures ($V_i/V_{i,ds}$)")

    def test_padding_view_is_present(self) -> None:
        """The ``PaddingRatio`` view shows the ratio of padding samples."""

        figures = plot_component_metrics(_component_metrics())
        axis = figures[_COMPONENT_VIEWS.index("PaddingRatio")].axes[0]
        self.assertEqual(axis.get_ylabel(), "ratio of padding samples")

    def test_close_after_saving_closes_every_figure(self) -> None:
        """Saved figures are closed when ``close_after_saving`` is true."""

        with tempfile.TemporaryDirectory() as folder:
            figures = plot_component_metrics(
                _component_metrics(),
                save_folder=folder,
                close_after_saving=True,
            )
        self.assertTrue(all(not plt.fignum_exists(figure.number) for figure in figures))


if __name__ == "__main__":
    unittest.main()
