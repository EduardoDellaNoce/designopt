"""Test single-run metric plots, supplied formatting, and saved figure outputs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.image import imread

from designopt.sso import plot_box_metrics, plot_component_metrics
from designopt.sso.models import BoxRunMetrics, ComponentRunMetrics, OptimizationPhase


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


class BoxMetricFigureSetTest(unittest.TestCase):
    """``plot_box_metrics`` renders the available box-run metric series."""

    def setUp(self) -> None:
        """Record the figures owned by other callers."""
        self._prior_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close this test's figures after success or failure."""
        for number in set(plt.get_fignums()) - self._prior_figures:
            plt.close(number)

    def test_available_metric_series_are_rendered(self) -> None:
        """Every view backed by the core metric fields becomes its own figure."""

        figures = plot_box_metrics(_box_metrics())
        self.assertTrue(figures)
        _assert_series(figures, [1.2, 1.7])
        _assert_series(figures, [1.0, 1.6])
        _assert_series(figures, [0.5, 0.8])
        for figure in figures:
            self.assertIsInstance(figure, Figure)
            self.assertTrue(any(axis.lines for axis in figure.axes))

    def test_optional_metric_series_are_rendered(self) -> None:
        """Populated optional interval, count, and timing fields appear in plotted data."""

        with tempfile.TemporaryDirectory() as folder:
            figures = plot_box_metrics(_full_box_metrics(), save_folder=folder)
            _assert_saved_figures(Path(folder))
        self.assertTrue(figures)
        _assert_series(figures, [0.4, 0.6])
        _assert_series(figures, [6.0, 9.0])
        _assert_series(figures, [0.01, 0.02])

    def test_metric_figures_are_saved_as_readable_images(self) -> None:
        """``save_folder`` writes readable images of the metric plots."""

        with tempfile.TemporaryDirectory() as folder:
            plot_box_metrics(_box_metrics(), save_folder=folder)
            _assert_saved_figures(Path(folder))

    def test_save_options_write_each_requested_image_format(self) -> None:
        """The ``formats`` option writes readable raster and vector images."""

        with tempfile.TemporaryDirectory() as folder:
            plot_box_metrics(
                _box_metrics(),
                save_folder=folder,
                save_options={"formats": ("png", "svg")},
            )
            _assert_saved_figures(Path(folder), ("png", "svg"))

    def test_close_after_saving_closes_every_figure(self) -> None:
        """Saved figures are closed when requested. Caller-owned figures remain open."""

        caller, axis = plt.subplots()
        axis.plot([0, 1], [2, 3])
        with tempfile.TemporaryDirectory() as folder:
            figures = plot_box_metrics(
                _box_metrics(),
                save_folder=folder,
                close_after_saving=True,
                save_options={"dpi": 50},
            )
            self.assertTrue(any(path.stat().st_size > 0 for path in Path(folder).glob("*.png")))
        self.assertTrue(figures)
        self.assertTrue(all(not plt.fignum_exists(figure.number) for figure in figures))
        self.assertTrue(plt.fignum_exists(caller.number))
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [2, 3], atol=1e-12)

    def test_figure_formatter_is_applied_to_every_figure(self) -> None:
        """The formatter applies its supplied style to each returned figure."""

        def formatter(figure: Figure) -> None:
            """Apply an observable style to each figure at the hook boundary."""
            figure.set_facecolor("#13579b")

        figures = plot_box_metrics(_box_metrics(), figure_formatter=formatter)
        self.assertTrue(figures)
        for figure in figures:
            np.testing.assert_allclose(
                figure.get_facecolor(), [19 / 255, 87 / 255, 155 / 255, 1], atol=1e-12
            )

    def test_line_options_reach_the_plotted_series(self) -> None:
        """``line_options`` still styles every plotted metric series."""

        figures = plot_box_metrics(_box_metrics(), line_options={"linewidth": 3.0})
        _assert_series(figures, [1.2, 1.7], linewidth=3.0)
        _assert_series(figures, [1.0, 1.6], linewidth=3.0)
        _assert_series(figures, [0.5, 0.8], linewidth=3.0)

    def test_total_measure_view_plots_before_and_after_trimming(self) -> None:
        """The measure plot shows before-trim and after-trim values with the phase boundary."""

        figures = plot_box_metrics(_box_metrics())
        plotted = [
            (np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float))
            for figure in figures
            for axis in figure.axes
            for line in axis.get_lines()
        ]
        for expected in ([1.2, 1.7], [1.0, 1.6]):
            self.assertTrue(
                any(
                    x.shape == (2,)
                    and y.shape == (2,)
                    and np.allclose(x, [1.0, 2.0], atol=1e-12)
                    and np.allclose(y, expected, atol=1e-12)
                    for x, y in plotted
                )
            )
        self.assertTrue(
            any(x.shape == (2,) and np.allclose(x, [1.0, 1.0], atol=1e-12) for x, _ in plotted)
        )


class ComponentMetricFigureSetTest(unittest.TestCase):
    """``plot_component_metrics`` renders the available component-run metric series."""

    def setUp(self) -> None:
        """Record the figures owned by other callers."""
        self._prior_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close this test's figures after success or failure."""
        for number in set(plt.get_fignums()) - self._prior_figures:
            plt.close(number)

    def test_available_metric_series_are_rendered(self) -> None:
        """Every view backed by the core metric fields becomes its own figure."""

        figures = plot_component_metrics(_component_metrics())
        self.assertTrue(figures)
        _assert_series(figures, [0.6, 0.8])
        _assert_series(figures, [0.2, 2 / 7])
        for figure in figures:
            self.assertTrue(any(axis.lines for axis in figure.axes))

    def test_optional_metric_series_are_rendered(self) -> None:
        """Populated optional component, count, and timing fields appear in plotted data."""

        with tempfile.TemporaryDirectory() as folder:
            figures = plot_component_metrics(_full_component_metrics(), save_folder=folder)
            _assert_saved_figures(Path(folder))
        self.assertTrue(figures)
        _assert_series(figures, [0.3, 0.4])
        _assert_series(figures, [6.0, 9.0])
        _assert_series(figures, [0.02, 0.03])

    def test_metric_figures_are_saved_as_readable_images(self) -> None:
        """``save_folder`` writes readable images of the metric plots."""

        with tempfile.TemporaryDirectory() as folder:
            plot_component_metrics(_component_metrics(), save_folder=folder)
            _assert_saved_figures(Path(folder))

    def test_close_after_saving_closes_every_figure(self) -> None:
        """Saved figures are closed when requested. Caller-owned figures remain open."""

        caller, axis = plt.subplots()
        axis.plot([0, 1], [2, 3])
        with tempfile.TemporaryDirectory() as folder:
            figures = plot_component_metrics(
                _component_metrics(),
                save_folder=folder,
                close_after_saving=True,
            )
            self.assertTrue(any(path.stat().st_size > 0 for path in Path(folder).glob("*.png")))
        self.assertTrue(figures)
        self.assertTrue(all(not plt.fignum_exists(figure.number) for figure in figures))
        self.assertTrue(plt.fignum_exists(caller.number))
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [2, 3], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
