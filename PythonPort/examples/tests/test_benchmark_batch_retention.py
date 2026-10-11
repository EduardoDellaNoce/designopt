"""Check batched benchmark observations and bounded projection evidence.

Use manual Booth values and sample-set invariants. All figures remain headless and
the tests release their own rendering data. Requested and observed training counts
remain distinct when an injected active learner stops early.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from designopt.point.benchmarks import BENCHMARK_REGISTRY
from designopt.surrogate.active_learning import ActiveLearningResult
from designopt.surrogate.models import GaussianProcessSurrogate
from examples.simple_examples.benchmarking_surrogate import (
    print_surrogate_summary,
    run_surrogate_sweep,
)
from examples.simple_examples.visualize_benchmark_functions import (
    _sample_design_batches,
    _SamplingOptions,
    compute_benchmark_statistics,
    plot_benchmark,
    plot_benchmark_2d_surface,
)


def test_default_booth_grid_recovers_manual_coupled_minimum() -> None:
    """The default grid includes [110/99,290/99], with residuals -3/99 and 15/99."""
    result = compute_benchmark_statistics("Booth", batch_size=137)
    assert result.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    assert result.number_evaluations == result.number_samples_requested
    np.testing.assert_allclose(np.min(result.design_samples, axis=0), [-10, -10], atol=1e-12)
    np.testing.assert_allclose(np.max(result.design_samples, axis=0), [10, 10], atol=1e-12)


def test_grid_batch_generator_bounds_work_and_covers_joint_coordinate_pairs() -> None:
    """Small batches still include every pair of the three manually selected coordinate levels."""
    batches = list(
        _sample_design_batches(
            BENCHMARK_REGISTRY["Booth"],
            options=_SamplingOptions(3, 3, 3, 2),
            rng=np.random.default_rng(17),
        )
    )
    assert all(len(designs) <= 2 for _, designs in batches)
    actual = sorted(map(tuple, np.vstack([designs for _, designs in batches])))
    np.testing.assert_allclose(
        actual,
        [
            (-10.0, -10.0),
            (-10.0, 0.0),
            (-10.0, 10.0),
            (0.0, -10.0),
            (0.0, 0.0),
            (0.0, 10.0),
            (10.0, -10.0),
            (10.0, 0.0),
            (10.0, 10.0),
        ],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("key", "settings"),
    [
        ("ForresterEtAl2008", {"n_samples_1d": 25}),
        ("Booth", {"n_levels_2d": 7}),
        ("Ackley-10-RegularLimits", {"n_samples_high_d": 31}),
    ],
)
def test_batch_partitions_preserve_statistics_and_retained_values(
    key: str, settings: dict[str, int]
) -> None:
    """The same private seed and domain produce the same observations across batch boundaries."""
    first = compute_benchmark_statistics(
        key, **settings, batch_size=3, maximum_projection_points=9, rng=np.random.default_rng(17)
    )
    second = compute_benchmark_statistics(
        key, **settings, batch_size=100, maximum_projection_points=9, rng=np.random.default_rng(17)
    )
    np.testing.assert_allclose(first.design_samples, second.design_samples, atol=1e-12)
    np.testing.assert_allclose(first.output_values, second.output_values, atol=1e-12)
    assert first.number_good == second.number_good
    assert first.per_output[0].minimum == pytest.approx(second.per_output[0].minimum)
    assert first.per_output[0].median == pytest.approx(second.per_output[0].median)
    assert first.per_output[0].std == pytest.approx(second.per_output[0].std)


def test_retention_keeps_full_statistics_and_spread_paired_evidence() -> None:
    """All nine manual Booth observations contribute; bounded retained rows remain paired."""
    result = compute_benchmark_statistics("Booth", n_levels_2d=3, maximum_projection_points=2)
    assert result.number_evaluations == 9
    assert result.number_good == 1
    assert result.percentage_good == pytest.approx(100 / 9)
    assert result.per_output[0].minimum == pytest.approx(74.0)
    assert result.per_output[0].median == pytest.approx(314.0)
    assert result.per_output[0].mean == pytest.approx(6666 / 9)
    sources = np.array(
        [
            [-10, -10],
            [-10, 0],
            [-10, 10],
            [0, -10],
            [0, 0],
            [0, 10],
            [10, -10],
            [10, 0],
            [10, 10],
        ]
    )
    responses = np.array([2594, 914, 234, 954, 74, 194, 314, 234, 1154])
    accepted = np.array([False, False, False, False, True, False, False, False, False])
    assert 0 < len(result.design_samples) <= 2
    assert len(np.unique(result.design_samples, axis=0)) == len(result.design_samples)
    source_indices = []
    for design, output, label in zip(
        result.design_samples, result.output_values, result.is_within_desired_limits, strict=True
    ):
        matches = np.flatnonzero(np.all(np.isclose(sources, design, atol=1e-12), axis=1))
        assert matches.size
        source_index = int(matches[0])
        source_indices.append(source_index)
        np.testing.assert_allclose(output, [responses[source_index]], atol=1e-12)
        assert label == accepted[source_index]
    assert np.ptp(source_indices) >= 4


def test_retained_projection_remains_renderable_without_inventing_a_surface() -> None:
    """Render retained classifications and reject a surface with omitted grid rows."""
    result = compute_benchmark_statistics("Booth", n_levels_2d=3, maximum_projection_points=2)
    with pytest.raises(ValueError, match="surface"):
        plot_benchmark_2d_surface(result)
    figures = plot_benchmark("Booth", statistics=result)
    try:
        displayed = []
        for figure in figures:
            FigureCanvasAgg(figure).draw()
            for axes in figure.axes:
                for collection in axes.collections:
                    displayed.extend(map(tuple, collection.get_offsets()))
        np.testing.assert_allclose(
            sorted(displayed), sorted(map(tuple, result.design_samples)), rtol=1e-12, atol=1e-12
        )
    finally:
        for figure in figures:
            figure.clear()


@pytest.mark.parametrize("value", [0, -1, True, 1.5, np.nan, np.inf])
@pytest.mark.parametrize("parameter", ["batch_size", "maximum_projection_points"])
def test_batch_and_retention_limits_require_positive_integer_counts(
    value: object, parameter: str
) -> None:
    """Invalid work and retention limits fail before evaluating any benchmark."""
    with pytest.raises(ValueError, match=parameter):
        compute_benchmark_statistics("Booth", **{parameter: value})  # type: ignore[arg-type]


def _stopped_learner(
    _factory: Callable[..., object],
    function: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    **_options: object,
) -> ActiveLearningResult:
    """Return only the initial observations to represent a bounded early acquisition stop."""
    values = np.asarray(function(initial)).reshape(len(initial), -1)
    return ActiveLearningResult(
        model=GaussianProcessSurrogate().fit(initial, values),
        design_samples=initial,
        measures=values,
        iterations=(),
        stop_reason="no_novel_designs",
    )


def _unavailable_learner(
    _factory: Callable[..., object],
    _function: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    **_options: object,
) -> ActiveLearningResult:
    """Return no model or observations after a ledger excludes every initial design."""
    return ActiveLearningResult(
        model=None,
        design_samples=np.empty((0, initial.shape[1])),
        measures=np.empty((0, 1)),
        iterations=(),
        stop_reason="no_novel_designs",
    )


def test_early_learning_stop_reports_actual_and_requested_training_counts() -> None:
    """An unavailable four-row checkpoint must remain a two-observation estimate."""
    results = run_surrogate_sweep(
        benchmark_keys=("Booth",),
        budgets=(2, 4),
        n_test_samples=8,
        active_learning_function=_stopped_learner,
    )
    points = results[0].active_learning
    assert [point.n_training_samples for point in points] == [2, 2]
    assert [point.requested_training_samples for point in points] == [2, 4]
    assert all(0 <= point.error_rate <= 1 for point in points)
    print_surrogate_summary(results)


def test_unavailable_learning_model_reports_reason_before_fitting_empty_data() -> None:
    """An exhausted initialization stops with its cause instead of an empty-data fitting error."""
    with pytest.raises(ValueError, match="no_novel_designs"):
        run_surrogate_sweep(
            benchmark_keys=("Booth",),
            budgets=(2,),
            n_test_samples=8,
            active_learning_function=_unavailable_learner,
        )
