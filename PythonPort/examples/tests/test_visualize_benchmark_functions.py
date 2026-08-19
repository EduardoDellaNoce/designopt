"""Behavioral tests for the recreated benchmark visualization example.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES_ROOT))

from visualize_benchmark_functions import (  # noqa: E402
    BenchmarkStatistics,
    compute_benchmark_statistics,
    plot_benchmark,
    plot_benchmark_1d,
    plot_benchmark_2d_projection,
    plot_benchmark_2d_surface,
    print_benchmark_statistics_table,
)


class TestComputeBenchmarkStatistics:
    def test_1d_benchmark_uses_a_structured_linspace_grid(self) -> None:
        result = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=25)
        assert result.design_samples.shape == (25, 1)
        assert result.output_values.shape == (25, 1)
        np.testing.assert_allclose(
            result.design_samples[:, 0], np.sort(result.design_samples[:, 0])
        )

    def test_gramacy_lee_grid_includes_its_finite_zero_endpoint(self) -> None:
        """The structured grid evaluates the registry's zero lower bound."""

        result = compute_benchmark_statistics("GramacyLee2012", n_samples_1d=25)
        assert result.design_samples[0, 0] == 0.0
        assert result.output_values[0, 0] == pytest.approx(5 * np.pi + 1)
        assert np.all(np.isfinite(result.output_values))

    def test_2d_benchmark_uses_a_structured_grid_of_the_requested_resolution(self) -> None:
        result = compute_benchmark_statistics("Booth", n_levels_2d=12)
        assert result.design_samples.shape == (144, 2)
        assert result.output_values.shape == (144, 1)

    def test_higher_dimensional_benchmark_uses_random_sampling(self) -> None:
        result = compute_benchmark_statistics("Ackley-10-RegularLimits", n_samples_high_d=64)
        assert result.design_samples.shape == (64, 10)

    def test_percentage_good_matches_the_within_limits_mask(self) -> None:
        result = compute_benchmark_statistics("Booth", n_levels_2d=20)
        expected = 100.0 * float(np.mean(result.is_within_desired_limits))
        assert result.percentage_good == pytest.approx(expected)

    def test_per_output_statistics_match_numpy_directly(self) -> None:
        result = compute_benchmark_statistics("Booth", n_levels_2d=20)
        (stats,) = result.per_output
        column = result.output_values[:, 0]
        assert stats.mean == pytest.approx(float(np.mean(column)))
        assert stats.median == pytest.approx(float(np.median(column)))
        assert stats.minimum == pytest.approx(float(np.min(column)))
        assert stats.maximum == pytest.approx(float(np.max(column)))

    def test_is_deterministic_for_structured_benchmarks(self) -> None:
        first = compute_benchmark_statistics("Booth", n_levels_2d=10)
        second = compute_benchmark_statistics("Booth", n_levels_2d=10)
        np.testing.assert_array_equal(first.output_values, second.output_values)


class TestPrintBenchmarkStatisticsTable:
    def test_returns_one_result_per_requested_benchmark(self) -> None:
        results = print_benchmark_statistics_table(("Booth", "Branin"))
        assert len(results) == 2
        assert all(isinstance(result, BenchmarkStatistics) for result in results)
        assert [result.benchmark_key for result in results] == ["Booth", "Branin"]


class TestPlotBenchmark:
    def test_1d_benchmark_returns_a_single_figure(self) -> None:
        statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=20)
        figure = plot_benchmark_1d(statistics, "ForresterEtAl2008")
        assert isinstance(figure, Figure)
        assert len(figure.axes) == 1
        curve = figure.axes[0].get_lines()[0]
        np.testing.assert_allclose(curve.get_ydata(), statistics.output_values[:, 0])

    def test_2d_surface_figure_has_a_3d_projection(self) -> None:
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=10)
        figure = plot_benchmark_2d_surface(statistics, "Booth")
        assert isinstance(figure, Figure)
        assert figure.axes[0].name == "3d"

    def test_2d_projection_figure_partitions_every_sample(self) -> None:
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=10)
        figure = plot_benchmark_2d_projection(statistics, "Booth", max_points=1000)
        scatters = figure.axes[0].collections
        assert len(scatters) == 2
        n_within = int(np.count_nonzero(statistics.is_within_desired_limits))
        n_outside = statistics.is_within_desired_limits.size - n_within
        assert scatters[0].get_offsets().shape[0] == n_within
        assert scatters[1].get_offsets().shape[0] == n_outside

    def test_projection_subsamples_when_above_the_point_limit(self) -> None:
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=20)
        figure = plot_benchmark_2d_projection(
            statistics, "Booth", max_points=50, rng=np.random.default_rng(3)
        )
        total_points = sum(
            collection.get_offsets().shape[0] for collection in figure.axes[0].collections
        )
        assert total_points == 50

    def test_dispatch_returns_one_figure_for_1d_and_two_for_2d(self) -> None:
        assert len(plot_benchmark("ForresterEtAl2008", rng=np.random.default_rng(1))) == 1
        assert len(plot_benchmark("Booth", rng=np.random.default_rng(1))) == 2

    def test_dispatch_returns_no_figure_for_higher_dimensional_benchmarks(self) -> None:
        assert plot_benchmark("Ackley-10-RegularLimits", rng=np.random.default_rng(1)) == ()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
