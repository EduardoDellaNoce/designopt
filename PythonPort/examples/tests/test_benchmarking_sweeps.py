"""Behavioral tests for the recreated benchmarking sweep study examples.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES_ROOT))

from benchmarking_solution_compensation_spaces import (  # noqa: E402
    CompensationBenchmarkResult,
    run_compensation_sweep,
)
from benchmarking_surrogate import (  # noqa: E402
    BenchmarkSurrogateResult,
    run_surrogate_sweep,
)


class TestCompensationSweep:
    def test_returns_one_result_per_requested_benchmark(self) -> None:
        results = run_compensation_sweep(
            benchmark_keys=("Booth", "Branin"), n_points_per_run=5, n_runs=1
        )
        assert len(results) == 2
        assert all(isinstance(result, CompensationBenchmarkResult) for result in results)
        assert [result.benchmark_key for result in results] == ["Booth", "Branin"]

    def test_every_mode_accounts_for_every_sample(self) -> None:
        results = run_compensation_sweep(benchmark_keys=("Booth",), n_points_per_run=6, n_runs=2)
        (result,) = results
        assert {mode.mode_name for mode in result.mode_results} == {"ModeA", "ModeB"}
        for mode in result.mode_results:
            assert mode.n_samples == 12
            assert mode.good_feasible_count + mode.bad_infeasible_count == mode.n_samples
            assert 0.0 <= mode.feasible_fraction <= 1.0

    def test_is_deterministic_given_the_same_seed(self) -> None:
        first = run_compensation_sweep(benchmark_keys=("Booth",), n_points_per_run=5, n_runs=1)
        second = run_compensation_sweep(benchmark_keys=("Booth",), n_points_per_run=5, n_runs=1)
        assert first == second

    def test_rejects_an_unknown_benchmark_key(self) -> None:
        with pytest.raises(KeyError):
            run_compensation_sweep(benchmark_keys=("NotARealBenchmark",))


class TestSurrogateSweep:
    def test_returns_one_result_per_requested_benchmark(self) -> None:
        results = run_surrogate_sweep(
            benchmark_keys=("Booth", "Branin"), budgets=(8, 10), n_test_samples=50
        )
        assert len(results) == 2
        assert all(isinstance(result, BenchmarkSurrogateResult) for result in results)

    def test_convergence_curves_cover_every_requested_budget(self) -> None:
        results = run_surrogate_sweep(
            benchmark_keys=("Booth",), budgets=(8, 12, 16), n_test_samples=50
        )
        (result,) = results
        assert [point.n_training_samples for point in result.random_gp] == [8, 12, 16]
        assert [point.n_training_samples for point in result.active_learning] == [8, 12, 16]
        for point in (*result.random_gp, *result.active_learning):
            assert 0.0 <= point.error_rate <= 1.0

    def test_active_learning_reuses_a_single_growing_trace(self) -> None:
        # The active-learning curve is built by truncating one cumulative
        # trace, so larger budgets must be supersets of smaller ones.
        results = run_surrogate_sweep(
            benchmark_keys=("Booth",), budgets=(8, 12), n_test_samples=50, seed=7
        )
        (result,) = results
        first, second = result.active_learning
        assert first.n_training_samples < second.n_training_samples

    def test_rejects_a_benchmark_with_more_than_one_output_limit(self) -> None:
        with pytest.raises(ValueError):
            run_surrogate_sweep(benchmark_keys=("TridZakharov",), budgets=(8,), n_test_samples=20)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
