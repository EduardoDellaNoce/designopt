"""Check benchmark samples, statistics, and plotted numeric geometry.

Use literal formula-based values and rendered coordinates to verify curve, surface, and
classification
content.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d

from examples.simple_examples.visualize_benchmark_functions import (
    BenchmarkStatistics,
    compute_benchmark_statistics,
    plot_benchmark,
    plot_benchmark_1d,
    plot_benchmark_2d_projection,
    plot_benchmark_2d_surface,
    print_benchmark_statistics_table,
)


def _assert_booth_surface(figure: Figure) -> None:
    """Locate the actual surface through projected formula-based corner heights."""
    FigureCanvasAgg(figure).draw()
    axes = next(axis for axis in figure.axes if axis.name == "3d")
    surfaces = [artist for artist in axes.collections if artist.get_array() is not None]
    assert surfaces
    corners = np.array([[-10, -10, 2594], [-10, 10, 234], [10, -10, 314], [10, 10, 1154]])
    x, y, _ = proj3d.proj_transform(*corners.T, axes.get_proj())
    expected = np.column_stack((x, y))
    assert any(
        all(
            np.any(
                np.linalg.norm(
                    np.vstack([path.vertices for path in artist.get_paths()]) - point,
                    axis=1,
                )
                < 1e-10
            )
            for point in expected
        )
        for artist in surfaces
    )


class TestComputeBenchmarkStatistics:
    def test_1d_benchmark_uses_a_structured_linspace_grid(self) -> None:
        """The Forrester grid spans [0, 1] uniformly and retains formula-based responses."""
        result = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=25)
        assert result.design_samples.shape == (25, 1)
        assert result.output_values.shape == (25, 1)
        np.testing.assert_allclose(
            np.diff(result.design_samples[:, 0]),
            1 / 24,
            atol=1e-12,
        )
        np.testing.assert_allclose(result.design_samples[[0, -1], 0], [0, 1], atol=1e-12)
        np.testing.assert_allclose(
            result.output_values[[0, 12, 24], 0],
            [3.027209981231713, 0.9092974268256817, 15.829731945974109],
            atol=1e-12,
        )

    def test_gramacy_lee_grid_includes_its_finite_zero_endpoint(self) -> None:
        """The structured grid evaluates the stored named list's zero lower bound."""

        result = compute_benchmark_statistics("GramacyLee2012", n_samples_1d=25)
        assert result.design_samples[0, 0] == pytest.approx(0.0, abs=1e-12)
        assert result.output_values[0, 0] == pytest.approx(5 * np.pi + 1)
        assert np.all(np.isfinite(result.output_values))

    def test_2d_benchmark_uses_a_structured_grid_of_the_requested_resolution(self) -> None:
        """A three-level Cartesian Booth grid associates each point with its literal value."""
        result = compute_benchmark_statistics("Booth", n_levels_2d=3)
        rows = np.column_stack((result.design_samples, result.output_values))
        np.testing.assert_allclose(
            sorted(map(tuple, rows)),
            [
                (-10, -10, 2594),
                (-10, 0, 914),
                (-10, 10, 234),
                (0, -10, 954),
                (0, 0, 74),
                (0, 10, 194),
                (10, -10, 314),
                (10, 0, 234),
                (10, 10, 1154),
            ],
            atol=1e-12,
        )

    def test_higher_dimensional_benchmark_uses_random_sampling(self) -> None:
        """Random draws stay bounded and varied and preserve two formula-based Ackley anchors."""

        class AnchorGenerator(np.random.Generator):
            """Keep random variation while supplying two known formula-based designs."""

            def uniform(self, low: object, high: object, size: object) -> np.ndarray:
                """Return bounded random rows with origin and all-two anchors."""
                samples = super().uniform(low, high, size)
                samples[:2] = [np.zeros(10), np.full(10, 2.0)]
                return samples

        result = compute_benchmark_statistics(
            "Ackley-10-RegularLimits",
            n_samples_high_d=64,
            rng=AnchorGenerator(np.random.PCG64(3)),
        )
        assert result.design_samples.shape == (64, 10)
        assert np.all((result.design_samples >= -5) & (result.design_samples <= 5))
        assert np.all(np.ptp(result.design_samples, axis=0) > 1)
        np.testing.assert_allclose(
            result.output_values[:2, 0], [0, 20 * (1 - np.exp(-0.4))], atol=1e-12
        )

    def test_four_corner_booth_statistics_have_analytic_values(self) -> None:
        """The four corner objectives are 2594, 314, 234 and 1154."""
        result = compute_benchmark_statistics("Booth", n_levels_2d=2)
        (stats,) = result.per_output
        assert result.percentage_good == pytest.approx(0.0, abs=1e-10)
        assert stats.mean == pytest.approx(1074.0)
        assert stats.median == pytest.approx(734.0)
        assert stats.minimum == pytest.approx(234.0)
        assert stats.maximum == pytest.approx(2594.0)

    def test_is_deterministic_for_structured_benchmarks(self) -> None:
        first = compute_benchmark_statistics("Booth", n_levels_2d=10)
        second = compute_benchmark_statistics("Booth", n_levels_2d=10)
        np.testing.assert_allclose(
            first.output_values, second.output_values, rtol=1e-12, atol=1e-12
        )


class TestPrintBenchmarkStatisticsTable:
    def test_returns_one_result_per_requested_benchmark(self) -> None:
        results = print_benchmark_statistics_table(("Booth", "Branin"))
        assert len(results) == 2
        assert all(isinstance(result, BenchmarkStatistics) for result in results)
        assert [result.benchmark_key for result in results] == ["Booth", "Branin"]


class TestPlotBenchmark:
    def test_1d_benchmark_returns_a_single_figure(self, request: pytest.FixtureRequest) -> None:
        statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=20)
        figure = plot_benchmark_1d(statistics)
        request.addfinalizer(figure.clear)
        assert isinstance(figure, Figure)
        curve = figure.axes[0].get_lines()[0]
        np.testing.assert_allclose(curve.get_ydata(), statistics.output_values[:, 0])

    def test_2d_surface_preserves_analytic_corner_heights(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Independent nonzero corner heights survive in the public drawn surface paths."""
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
        figure = plot_benchmark_2d_surface(statistics)
        request.addfinalizer(figure.clear)
        assert isinstance(figure, Figure)
        assert figure.axes[0].name == "3d"
        _assert_booth_surface(figure)

    def test_2d_projection_figure_partitions_every_sample(
        self, request: pytest.FixtureRequest
    ) -> None:
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=10)
        figure = plot_benchmark_2d_projection(statistics, max_points=1000)
        request.addfinalizer(figure.clear)
        scatters = figure.axes[0].collections
        for within, color in ((True, "tab:green"), (False, "tab:red")):
            expected = statistics.design_samples[statistics.is_within_desired_limits == within]
            displayed = [
                point
                for artist in scatters
                if np.allclose(artist.get_facecolor(), to_rgba(color))
                for point in artist.get_offsets()
            ]
            np.testing.assert_allclose(
                sorted(map(tuple, displayed)), sorted(map(tuple, expected)), atol=1e-12
            )
        assert sum(len(artist.get_offsets()) for artist in scatters) == len(
            statistics.design_samples
        )

    def test_projection_subsamples_when_above_the_point_limit(
        self, request: pytest.FixtureRequest
    ) -> None:
        """The requested cap contains unique source designs with their correct classes."""
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=20)
        figure = plot_benchmark_2d_projection(
            statistics, max_points=50, rng=np.random.default_rng(3)
        )
        request.addfinalizer(figure.clear)
        total_points = sum(
            collection.get_offsets().shape[0] for collection in figure.axes[0].collections
        )
        assert total_points == 50
        shown = []
        for collection in figure.axes[0].collections:
            within = np.allclose(collection.get_facecolor(), to_rgba("tab:green"))
            eligible = statistics.design_samples[statistics.is_within_desired_limits == within]
            points = np.asarray(collection.get_offsets())
            for point in points:
                assert np.any(np.all(np.isclose(eligible, point, rtol=1e-12, atol=1e-12), axis=1))
            shown.extend(points)
        shown_array = np.asarray(shown)
        separation = np.linalg.norm(shown_array[:, None, :] - shown_array[None, :, :], axis=2)
        assert np.all(separation[np.triu_indices(len(shown), k=1)] > 1e-12)

    def test_dispatch_renders_curve_surface_and_projection_content(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Dispatch exposes the requested curve, surface and classified source designs."""
        one = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=3)
        curves = plot_benchmark("ForresterEtAl2008", statistics=one)
        for figure in curves:
            request.addfinalizer(figure.clear)
        assert any(
            np.asarray(line.get_xdata()).shape == (3,)
            and np.allclose(line.get_xdata(), [0, 0.5, 1])
            and np.allclose(
                line.get_ydata(), [3.027209981231713, 0.9092974268256817, 15.829731945974109]
            )
            for figure in curves
            for axes in figure.axes
            for line in axes.lines
        )
        two = compute_benchmark_statistics("Booth", n_levels_2d=2)
        figures = plot_benchmark("Booth", statistics=two)
        for figure in figures:
            request.addfinalizer(figure.clear)
        surface = next(
            figure for figure in figures if any(axes.name == "3d" for axes in figure.axes)
        )
        _assert_booth_surface(surface)
        displayed = [
            tuple(point)
            for figure in figures
            for axes in figure.axes
            if axes.name != "3d"
            for artist in axes.collections
            for point in artist.get_offsets()
        ]
        np.testing.assert_allclose(
            sorted(displayed), [(-10, -10), (-10, 10), (10, -10), (10, 10)], atol=1e-12
        )

    def test_dispatch_returns_no_figure_for_higher_dimensional_benchmarks(self) -> None:
        assert plot_benchmark("Ackley-10-RegularLimits", rng=np.random.default_rng(1)) == ()


@pytest.mark.parametrize("plot_kind", ["curve", "surface", "projection"])
def test_concrete_plot_helpers_preserve_supplied_figure_and_caller_content(
    plot_kind: str, request: pytest.FixtureRequest
) -> None:
    """Draw each plot in a caller-owned headless figure while retaining existing numeric content.

    Public accessors check figure ownership, the caller's original line, and analytic plot data.
    Cleanup clears only the figure allocated by this test, including after an assertion failure.
    """
    figure = Figure(figsize=(6.5, 5.5))
    FigureCanvasAgg(figure)
    request.addfinalizer(figure.clear)
    original_axes = figure.add_axes((0.02, 0.02, 0.15, 0.15))
    (original_line,) = original_axes.plot([0.0, 1.0], [2.0, 3.0])
    if plot_kind == "curve":
        statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=3)
        returned = plot_benchmark_1d(statistics, figure=figure)
        assert any(
            np.asarray(line.get_xdata()).shape == (3,)
            and np.allclose(line.get_xdata(), [0.0, 0.5, 1.0], atol=1e-12)
            and np.allclose(
                line.get_ydata(),
                [3.027209981231713, 0.9092974268256817, 15.829731945974109],
                atol=1e-12,
            )
            for axes in returned.axes
            for line in axes.lines
        )
    elif plot_kind == "surface":
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
        returned = plot_benchmark_2d_surface(statistics, figure=figure)
        _assert_booth_surface(returned)
    else:
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
        returned = plot_benchmark_2d_projection(statistics, figure=figure)
        displayed = [
            tuple(point)
            for axes in returned.axes
            for collection in axes.collections
            for point in collection.get_offsets()
        ]
        np.testing.assert_allclose(
            sorted(displayed), [(-10, -10), (-10, 10), (10, -10), (10, 10)], atol=1e-12
        )
    assert returned is figure
    assert original_axes in returned.axes
    assert original_line in original_axes.lines
    np.testing.assert_allclose(original_line.get_xdata(), [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(original_line.get_ydata(), [2.0, 3.0], atol=1e-12)
    returned.canvas.draw()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
