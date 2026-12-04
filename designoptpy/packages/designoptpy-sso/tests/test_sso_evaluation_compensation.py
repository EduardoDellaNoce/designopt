# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the compensation evaluator, which searches B-space for each fixed A-space row,
and its optimizer adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Never

import numpy as np
import pytest
from numpy.typing import NDArray

from designoptpy.core import DesignEvaluation, DesignEvaluator, deficit_to_label_score
from designoptpy.core.arrays import FloatArray
from designoptpy.sso import (
    CompensationEvaluationMetadata,
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationScoring,
    MultiFidelityEvaluator,
    scipy_compensation_optimizer,
)


class CircleEvaluator:
    """Evaluate the squared distance against the squared-radius limit 0.5."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the squared distance minus 0.5, with no physical requirements."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the performance deficit -1 and the physical deficit 1 for each design."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _constant(samples: np.ndarray) -> DesignEvaluation:
    """Return the satisfied deficit -1 for each design, with no physical requirements."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _quadratic(samples: np.ndarray) -> DesignEvaluation:
    """Return the deficits B**2 + 1 and an inactive -inf, where B is coordinate one."""
    performance = np.column_stack((samples[:, 1] ** 2 + 1, np.full(len(samples), -np.inf)))
    return DesignEvaluation(performance, np.empty((len(samples), 0)))


def _compensation(
    base: DesignEvaluator | Callable[[FloatArray], DesignEvaluation], **options: object
) -> CompensationEvaluator:
    """Fix coordinate 0 in A-space and search coordinate 1 in B-space [0, 1] from 0.2."""
    return CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=np.array([0.2]),
        use_b_space_center=False,
        use_closest_evaluated=False,
        **options,
    )


def test_constructor_partitions_full_space_inputs() -> None:
    """Full-design bounds, initial design, and components split into A-space and B-space parts."""

    class CountingEvaluator:
        """Return the boundary deficit 0 for every design."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return one zero performance deficit per row, with no physical requirements."""
            return DesignEvaluation(
                np.zeros((samples.shape[0], 1)),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = CompensationEvaluator(
        CountingEvaluator(),
        np.array([True, False, True]),
        np.array([0.0, -1.0, 10.0]),
        np.array([2.0, 1.0, 20.0]),
        b_space_initial_design=np.array([1.0, 0.25, 15.0]),
        component_index=[[0, 1], [2]],
    )
    np.testing.assert_allclose(evaluator.a_space_lower_bound, [0.0, 10.0])
    np.testing.assert_allclose(evaluator.a_space_upper_bound, [2.0, 20.0])
    np.testing.assert_allclose(evaluator.a_space_initial_design, [1.0, 15.0])
    assert evaluator.a_space_component_index == ((0,), (1,))
    np.testing.assert_allclose(evaluator.b_space_lower_bound, [-1.0])
    np.testing.assert_allclose(evaluator.b_space_upper_bound, [1.0])
    np.testing.assert_allclose(evaluator.b_space_initial_design, [0.25])

    b_space_only = CompensationEvaluator(
        CountingEvaluator(),
        np.array([True, False, True]),
        np.array([0.0, -1.0, 10.0]),
        np.array([2.0, 1.0, 20.0]),
        b_space_initial_design=np.array([0.25]),
    )
    assert b_space_only.a_space_initial_design is None
    assert b_space_only.a_space_component_index == ()


def test_component_index_remapping_drops_b_space_and_empty_components() -> None:
    """A-space component remapping drops B-space columns and emptied components."""

    class CountingEvaluator:
        """Return the boundary deficit 0 for every design."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return one zero performance deficit per row, with no physical requirements."""
            return DesignEvaluation(
                np.zeros((samples.shape[0], 1)),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = CompensationEvaluator(
        CountingEvaluator(),
        np.array([True, False, True, False, True]),
        np.zeros(5),
        np.ones(5),
        component_index=[[1, 3], [0, 4], [2]],
    )
    assert evaluator.a_space_component_index == ((0, 2), (1,))

    with pytest.raises(ValueError, match="component indices"):
        CompensationEvaluator(
            CountingEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            component_index=[[0, 2]],
        )


@pytest.mark.parametrize(
    "option,value",
    [
        ("b_space_initial_design", [np.nan]),
        ("additional_initial_designs", [[np.inf]]),
        ("precomputed_optimal_sample", [[0.0, np.nan]]),
        ("component_index", [[0.5]]),
    ],
)
def test_compensation_rejects_invalid_initial_data(
    option: str, value: list[float] | list[list[float]]
) -> None:
    """Nonfinite initial designs or noninteger component indices raise at construction."""
    options: dict[str, list[float] | list[list[float]]] = {option: value}
    with pytest.raises(ValueError, match=option):
        CompensationEvaluator(_Deficits(), [True, False], [0, 0], [1, 1], **options)


@pytest.mark.parametrize("source", ["given", "additional", "cached", "current"])
def test_compensation_rejects_outside_starts(source: str) -> None:
    """Each B-space start source raises for an outside B value instead of clipping it."""
    options: dict[str, object] = {}
    if source == "given":
        options["b_space_initial_design"] = np.array([2.0])
    elif source == "additional":
        options["additional_initial_designs"] = np.array([[2.0]])
    elif source == "cached":
        options["precomputed_optimal_sample"] = np.array([[0.4, 2.0]])
    else:
        options["accept_full_space_sample"] = True
    with pytest.raises(ValueError, match="B-space bounds"):
        evaluator = CompensationEvaluator(_quadratic, [True, False], [0, 0], [1, 1], **options)
        evaluator.evaluate(np.array([[0.4, 2.0]]) if source == "current" else np.array([[0.4]]))


@pytest.mark.parametrize("full_input", [False, True])
def test_compensation_full_bounds_reject_outside_a_before_base_work(full_input: bool) -> None:
    """An outside fixed A coordinate raises before base work, in either input form."""

    def unexpected(samples: np.ndarray) -> Never:
        """Fail when an outside A row reaches the base evaluator."""
        raise AssertionError("base work for outside A")

    evaluator = _compensation(unexpected, accept_full_space_sample=full_input)
    rows = [[1.01, 0.2]] if full_input else [[1.01]]
    with pytest.raises(ValueError, match="A-space"):
        evaluator.evaluate(np.asarray(rows))


def test_compensation_accepts_exact_a_boundaries_and_b_only_domain() -> None:
    """Rows on the A-space boundary and rows with B-only bounds are accepted."""
    result = _compensation(_constant).evaluate(np.array([[0.0], [1.0]]))
    assert np.all(result.performance_deficit < 0)
    b_only = CompensationEvaluator(_constant, [True, False], [0.2], [0.2])
    assert np.all(b_only.evaluate(np.array([[100.0]])).performance_deficit < 0)


def test_b_only_bounds_keep_a_domain_unavailable_and_support_fixed_b() -> None:
    """B-only bounds leave the A-space domain unset and allow a fixed B coordinate."""
    evaluator = CompensationEvaluator(
        _quadratic,
        [True, False],
        [0.2],
        [0.2],
        maximum_optimizations=1,
        save_b_space_optimal=True,
    )
    assert evaluator.a_space_lower_bound is None
    assert evaluator.a_space_upper_bound is None
    result = evaluator.evaluate(np.array([[100.0]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    # The fixed B = 0.2 gives the deficit 0.2**2 + 1 = 1.04.
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)


def test_compensation_full_space_requires_opt_in() -> None:
    """Full A/B design rows raise unless full-space input is enabled."""
    evaluator = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
    )
    with pytest.raises(ValueError, match="full-space"):
        evaluator.evaluate(np.zeros((1, 2)))


@pytest.mark.parametrize(
    ("lower", "upper", "center"),
    [(1e308, 1.1e308, 1.05e308), (-1.1e308, -1e308, -1.05e308), (-1e308, 1e308, 0.0)],
)
def test_compensation_midpoint_remains_finite_at_extreme_bounds(
    lower: float,
    upper: float,
    center: float,
) -> None:
    """The default B-space midpoint stays finite when the bound sum or span overflows."""
    result = CompensationEvaluator(
        _constant,
        [True, False],
        [0, lower],
        [1, upper],
        use_closest_evaluated=False,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert result.metadata.b_space_optimal[0, 0] == pytest.approx(center, rel=1e-14, abs=1e-12)


def test_no_enabled_compensation_start_is_rejected() -> None:
    """Disabling every B-space start source raises instead of inventing a start."""

    class TargetEvaluator:
        """Accept B coordinates within 1e-8 of 0.1."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |B - 0.1| - 1e-8, with no physical requirements."""
            return DesignEvaluation(
                (np.abs(samples[:, 1] - 0.1) - 1e-8)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    no_starts = CompensationEvaluator(
        TargetEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
    )
    with pytest.raises(ValueError, match="no B-space initial design"):
        no_starts.evaluate(np.array([[0.5]]))


def test_sample_and_given_initial_design_sources_are_independent() -> None:
    """Full-row B values and configured B starts are enabled separately."""

    class TargetEvaluator:
        """Accept B coordinates within 1e-8 of the constructor target."""

        def __init__(self, target: float) -> None:
            """Store the target B coordinate."""
            self.target = target

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |B - target| - 1e-8, with no physical requirements."""
            return DesignEvaluation(
                (np.abs(samples[:, 1] - self.target) - 1e-8)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    sample = CompensationEvaluator(
        TargetEvaluator(0.25),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        b_space_initial_design=np.array([0.9]),
        accept_full_space_sample=True,
        use_sample_current=True,
        use_given_initial=False,
        use_b_space_center=False,
        use_closest_evaluated=False,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.4, 0.25]]))
    assert isinstance(sample.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(sample.metadata.b_space_optimal, [[0.25]])
    np.testing.assert_array_equal(sample.metadata.number_initial_evaluations, [1])

    given = CompensationEvaluator(
        TargetEvaluator(0.7),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        b_space_initial_design=np.array([0.7]),
        accept_full_space_sample=True,
        use_sample_current=False,
        use_given_initial=True,
        use_b_space_center=False,
        use_closest_evaluated=False,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.4, 0.25]]))
    assert isinstance(given.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(given.metadata.b_space_optimal, [[0.7]])
    np.testing.assert_array_equal(given.metadata.number_initial_evaluations, [1])


def test_precomputed_nearest_start_retains_target_and_count() -> None:
    """The nearest precomputed B start keeps its B value and initial-evaluation count."""

    class TargetEvaluator:
        """Accept B coordinates within 1e-8 of 0.1."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |B - 0.1| - 1e-8, with no physical requirements."""
            return DesignEvaluation(
                (np.abs(samples[:, 1] - 0.1) - 1e-8)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    cached = CompensationEvaluator(
        TargetEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        precomputed_optimal_sample=np.array([[0.0, 0.1], [1.0, 0.9]]),
        use_given_initial=False,
        use_b_space_center=False,
        maximum_closest_evaluated=1,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.05]]))
    assert isinstance(cached.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(cached.metadata.b_space_optimal, [[0.1]])
    np.testing.assert_array_equal(cached.metadata.number_initial_evaluations, [1])


def test_additional_start_flag_is_independent_and_accepted_initials_cache_with_bound() -> None:
    """A disabled additional start is skipped, and the accepted-design cache keeps its cap."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return the satisfied deficit -1 for each design."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    evaluator = _compensation(
        good,
        additional_initial_designs=np.array([[0.8]]),
        use_additional_initial=False,
        append_new_closest=True,
        maximum_cached_designs=2,
    )
    result = evaluator.evaluate(np.array([[0.1], [0.3], [0.5]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1, 1, 1])
    assert evaluator.precomputed_optimal_sample.shape[0] <= 2
    assert evaluator.precomputed_optimal_sample.shape[0] > 0
    # Every accepted B is the configured start 0.2, never the disabled start 0.8.
    np.testing.assert_allclose(evaluator.precomputed_optimal_sample[:, 1], 0.2, atol=1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] >= 0.1 - 1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] <= 0.5 + 1e-12)


def _b_target(target: float) -> Callable[[np.ndarray], DesignEvaluation]:
    """Return a base evaluator that accepts B within 1e-8 of the target."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return |B - target| - 1e-8, with no physical requirements."""
        deficit = np.abs(samples[:, -1] - target) - 1e-8
        return DesignEvaluation(deficit[:, None], np.empty((len(samples), 0)))

    return evaluate


@pytest.mark.parametrize("normalize, expected", [(True, 0.1), (False, 0.9)])
def test_nearby_witness_distance_uses_normalized_a_coordinates(
    normalize: bool, expected: float
) -> None:
    """Nearest-witness selection uses normalized A-space coordinates when enabled."""
    result = CompensationEvaluator(
        _b_target(0.1),
        [True, True, False],
        [0, 0, 0],
        [100, 1, 1],
        # Unit coordinates give the distances 0.1 to (10, 0) and 0.9 to (0, 0.9).
        # Physical coordinates give 10 and 0.9, so the witness (0, 0.9) wins.
        # One start and no solver run make the selected witness the returned design.
        precomputed_optimal_sample=np.array([[10.0, 0.0, 0.1], [0.0, 0.9, 0.9]]),
        maximum_closest_evaluated=1,
        maximum_optimizations=0,
        use_given_initial=False,
        use_b_space_center=False,
        a_space_normalize_dimensions=normalize,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.0, 0.0]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[expected]], atol=0)


@pytest.mark.parametrize(
    ("metric", "expected"), [("euclidean", 0.1), ("seuclidean", 0.9), ("mahalanobis", 0.9)]
)
def test_scaled_witness_metrics_use_the_spread_of_the_stored_witnesses(
    metric: str, expected: float
) -> None:
    """Scaled witness metrics use the spread of the stored witnesses, not the query batch."""
    # The witnesses spread 0.41 on A axis 1 and 0.057 on A axis 2. From the query (0.5, 0.5),
    # (0.5, 0.58) is 0.08 away and (0.6, 0.5) is 0.1 away, so Euclidean selects B = 0.1.
    # Scaled by the witness spread, they are 1.40 and 0.24 apart (Mahalanobis: 1.91 and 0.33),
    # so both scaled metrics select B = 0.9. The other batch rows widen the axis-2 spread,
    # so statistics from the batch would make the scaled metrics also select 0.1.
    witnesses = np.array([[0.5, 0.58, 0.1], [0.6, 0.5, 0.9], [1.0, 0.55, 0.5], [0.0, 0.45, 0.3]])
    result = CompensationEvaluator(
        _constant,
        [True, True, False],
        [0, 0, 0],
        [1, 1, 1],
        precomputed_optimal_sample=witnesses,
        maximum_closest_evaluated=1,
        maximum_optimizations=0,
        use_given_initial=False,
        use_b_space_center=False,
        a_space_distance_metric=metric,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5, 0.5], [0.4, 0.0], [0.7, 1.0]]))
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(result.metadata.b_space_optimal[0], [expected], atol=0)


@pytest.mark.parametrize("distance", [np.nan, np.inf, -1.0])
def test_a_space_path_rejects_an_unusable_distance(distance: float) -> None:
    """A NaN, infinite, or negative A-space distance raises a ValueError that names the metric."""

    def unusable(first: np.ndarray, second: np.ndarray) -> float:
        """Return the parametrized distance."""
        return distance

    evaluator = _compensation(_quadratic, a_space_distance_metric=unusable)
    with pytest.raises(ValueError, match="'unusable' returned a distance that is not finite"):
        evaluator.evaluate(np.array([[0.1], [0.9]]))


def test_additional_start_precedes_the_b_space_center() -> None:
    """The additional start comes before the B-space center in the start order."""

    def negative_b(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit -B, with no physical requirements."""
        return DesignEvaluation(-samples[:, 1:2], np.empty((len(samples), 0)))

    result = CompensationEvaluator(
        negative_b,
        [True, False],
        [0, 0],
        [1, 1],
        additional_initial_designs=np.array([[0.75]]),
        use_closest_evaluated=False,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.5]]))
    # The deficit -B accepts both 0.75 and the center 0.5.
    # The first satisfying start stops the search.
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.75]], atol=0)
    np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [1])


def test_default_store_keeps_every_supplied_witness_and_a_cap_acts_after_the_call() -> None:
    """The witness store keeps every supplied row, and its cap acts only after the call."""
    # More than 1024 rows, so that a hidden default cap would truncate them.
    witnesses = np.column_stack((np.linspace(0.0, 1.0, 1025), np.full(1025, 0.1)))
    kept = CompensationEvaluator(
        _constant, [True, False], [0, 0], [1, 1], precomputed_optimal_sample=witnesses
    ).precomputed_optimal_sample
    assert kept is not None
    np.testing.assert_array_equal(kept, witnesses)
    evaluator = CompensationEvaluator(
        _b_target(0.1),
        [True, False],
        [0, 0],
        [1, 1],
        precomputed_optimal_sample=np.array([[0.0, 0.1]]),
        use_given_initial=False,
        use_b_space_center=False,
        append_new_closest=True,
        maximum_cached_designs=0,
        save_b_space_optimal=True,
    )
    # The cap 0 empties only the store kept after the call.
    # During the call, the supplied witness still gives the satisfying start B = 0.1.
    result = evaluator.evaluate(np.array([[0.05]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.1]], atol=0)
    assert evaluator.precomputed_optimal_sample is None


@pytest.mark.parametrize("noisy, expected", [(False, 1), (True, 3)])
def test_compensation_repeat_policy_counts_actual_initial_work(noisy: bool, expected: int) -> None:
    """Identical starts are evaluated once, unless noisy repeats are enabled."""
    result = _compensation(
        _quadratic,
        additional_initial_designs=np.array([[0.2], [0.2]]),
        noisy_repeats=noisy,
        maximum_optimizations=0,
    ).evaluate(np.array([[0.4]]))
    # The configured start and both additional starts are all B = 0.2.
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [expected])


def test_batched_starts_keep_the_selection_counts_and_row_metadata() -> None:
    """Batched starts match per-start results and make one base call per A row."""

    class Model:
        """Count calls and return a row-independent deficit with the B column as metadata."""

        def __init__(self) -> None:
            """Start the call counter at zero."""
            self.calls = 0

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return (B - A / 2)**2 - 0.01 per row and the B column as metadata."""
            self.calls += 1
            deficit = (samples[:, 1] - samples[:, 0] / 2) ** 2 - 0.01
            return DesignEvaluation(
                deficit[:, None], np.empty((samples.shape[0], 0)), samples[:, 1].copy()
            )

    def run(adapter: Callable[[object, int], object] | None) -> tuple[DesignEvaluation, int]:
        """Evaluate three A rows from four starts; a None adapter evaluates one start per call."""
        model = Model()
        evaluator = CompensationEvaluator(
            model,
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            additional_initial_designs=np.array([[0.1], [0.3], [0.5], [0.7]]),
            do_not_optimize_if_initial_is_valid=False,
            maximum_optimizations=0,
            save_b_space_optimal=True,
            save_base_evaluation_metadata_optimal=True,
            start_batch_row_metadata=adapter,
        )
        return evaluator.evaluate(np.array([[0.2], [0.6], [1.0]])), model.calls

    # The model is row-independent and the initial shortcut is off,
    # so both paths evaluate the same designs.
    single, single_calls = run(None)
    batched, batched_calls = run(lambda metadata, row: np.asarray(metadata)[row])
    single_meta = single.metadata
    batched_meta = batched.metadata
    assert isinstance(single_meta, CompensationEvaluationMetadata)
    assert isinstance(batched_meta, CompensationEvaluationMetadata)
    np.testing.assert_array_equal(batched.performance_deficit, single.performance_deficit)
    np.testing.assert_array_equal(batched_meta.b_space_optimal, single_meta.b_space_optimal)
    np.testing.assert_array_equal(
        batched_meta.number_of_evaluations, single_meta.number_of_evaluations
    )
    np.testing.assert_array_equal(
        np.ravel(batched_meta.base_evaluation_metadata_optimal),
        np.ravel(single_meta.base_evaluation_metadata_optimal),
    )
    assert single_calls == int(np.sum(single_meta.number_of_evaluations))
    assert batched_calls == 3


def test_zero_optimization_budget_returns_best_initial_design() -> None:
    """A zero optimizer budget still evaluates every start and returns the best one."""

    class ScoreEvaluator:
        """Return the always-violated deficit 1 + B**2."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit 1 + B**2, with no physical requirements."""
            return DesignEvaluation(
                (1.0 + samples[:, 1] ** 2)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    result = CompensationEvaluator(
        ScoreEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        additional_initial_designs=np.array([[0.8], [0.2]]),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
        maximum_optimizations=0,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    # The start B = 0.2 gives 1 + 0.2**2 = 1.04, below 1.64 for B = 0.8.
    np.testing.assert_allclose(result.performance_deficit, [[1.04]])
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04])
    np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [2])


def test_physical_feasibility_precedes_performance_score() -> None:
    """A physically feasible start wins over an infeasible start with a better score."""

    class FeasibilityEvaluator:
        """Give B > 0.5 the better performance but a physical violation."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return performance 0.1 if B > 0.5, else 1, and the physical deficit B - 0.5."""
            b_space = samples[:, 1]
            performance = np.where(b_space > 0.5, 0.1, 1.0)[:, None]
            physical = (b_space - 0.5)[:, None]
            return DesignEvaluation(performance, physical)

    result = CompensationEvaluator(
        FeasibilityEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        additional_initial_designs=np.array([[0.8], [0.2]]),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
        maximum_optimizations=0,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    # B = 0.8 has the better performance 0.1 but violates the physical requirement.
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
    np.testing.assert_allclose(result.performance_deficit, [[1.0]])
    np.testing.assert_allclose(result.physical_feasibility_deficit, [[-0.3]])


def test_best_unsuccessful_optimization_is_retained() -> None:
    """Unsuccessful optimizations keep the best evaluated design."""

    class ScoreEvaluator:
        """Return the always-violated deficit 1 + B**2."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit 1 + B**2, with no physical requirements."""
            return DesignEvaluation(
                (1.0 + samples[:, 1] ** 2)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    def unchanged_optimizer(
        evaluate_b_space: Callable[[np.ndarray], DesignEvaluation],
        initial_design: np.ndarray,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Evaluate the initial B design once and return it unchanged."""
        del lower_bound, upper_bound
        evaluated = evaluate_b_space(initial_design)
        score = float(evaluated.performance_deficit[0, 0])
        return CompensationOptimizationStep(initial_design.copy(), evaluated, score)

    optimized = CompensationEvaluator(
        ScoreEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        optimizer=unchanged_optimizer,
        additional_initial_designs=np.array([[0.8], [0.2]]),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        maximum_optimizations=2,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(optimized.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(optimized.metadata.b_space_optimal, [[0.2]])


def test_compensation_preserves_better_initial_design_after_failed_solver() -> None:
    """A worse failed solver proposal does not replace a better feasible start."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit B - 0.5, so B below 0.5 is satisfied."""
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def worse(
        evaluate_b: Callable[[np.ndarray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **options: object,
    ) -> CompensationOptimizationStep:
        """Return the violating B = 1 with a better score and a failure flag."""
        candidate = np.array([1.0])
        return CompensationOptimizationStep(
            candidate, evaluate_b(candidate), 0.5, {"success": False}
        )

    evaluator = CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=np.array([0.0]),
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        optimizer=worse,
        save_b_space_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    # The start B = 0 gives -0.5; the solver proposal B = 1 gives 0.5.
    np.testing.assert_allclose(result.performance_deficit, [[-0.5]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.0]], atol=1e-12)


def test_compensation_verifies_stale_solver_evidence_and_counts_every_row() -> None:
    """Unevaluated solver evidence cannot replace a better start, and every base row counts."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record each base row and return the _quadratic deficits."""
        observed.extend(samples.copy())
        return _quadratic(samples)

    def dishonest(
        evaluate_b: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Claim B = 0.9 with stale good evidence and never evaluate it."""
        del evaluate_b, initial, lower, upper
        stale = DesignEvaluation([[-1, -np.inf]], np.empty((1, 0)))
        return CompensationOptimizationStep(np.array([0.9]), stale, -100)

    evaluator = _compensation(
        base,
        optimizer=dishonest,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        append_new_closest=True,
    )
    result = evaluator.evaluate(np.array([[0.4]]))
    # The claimed B = 0.9 really gives 1.81; the start B = 0.2 gives 1.04.
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)
    assert np.isneginf(result.performance_deficit[0, 1])
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04], atol=1e-12)
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [len(observed)])
    np.testing.assert_allclose(np.asarray(observed)[:, 0], 0.4, atol=1e-12)
    assert np.all((np.asarray(observed)[:, 1] >= 0) & (np.asarray(observed)[:, 1] <= 1))
    assert evaluator.precomputed_optimal_sample is None


def test_compensation_counts_callback_work_and_reuses_final_verification_without_retention() -> (
    None
):
    """Solver callback work counts for each row, and final verification reuses its evidence."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record each base row and return the _quadratic deficits."""
        observed.extend(samples.copy())
        return _quadratic(samples)

    def solver(
        evaluate_b: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Evaluate B = 0.7 and B = 0.1, and return B = 0.1."""
        del initial, lower, upper
        evaluate_b(np.array([0.7]))
        result = evaluate_b(np.array([0.1]))
        return CompensationOptimizationStep(np.array([0.1]), result, 999)

    result = _compensation(base, optimizer=solver).evaluate(np.array([[0.4], [0.5]]))
    # One start plus two solver queries per row; the final check reuses the B = 0.1 evidence.
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [3, 3])
    assert sum(result.metadata.number_of_evaluations) == len(observed)
    assert result.metadata.optimization_method_output is None
    assert result.metadata.final_evaluation_source == ("verified", "verified")
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.01, 1.01], atol=1e-12)


def test_compensation_reuses_known_successful_solver_design_without_new_model_work() -> None:
    """Final verification reuses owned successful solver evidence without new model work."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record each base row and return the satisfied deficit -1."""
        observed.extend(samples.copy())
        return _constant(samples)

    def solver(
        callback: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Evaluate the initial design and return it with that evidence."""
        result = callback(initial)
        return CompensationOptimizationStep(initial, result, -1)

    result = _compensation(
        base, optimizer=solver, do_not_optimize_if_initial_is_valid=False
    ).evaluate(np.array([[0.5]]))
    assert len(observed) == 1
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1])


@pytest.mark.parametrize("nested", [False, True])
def test_compensation_counts_direct_base_rows_for_nested_evaluators(nested: bool) -> None:
    """Compensation counts direct base queries apart from nested low- and high-fidelity calls."""
    leaf_rows = [0, 0]

    def low(samples: FloatArray) -> DesignEvaluation:
        """Count low-fidelity rows and return the satisfied deficit -1."""
        leaf_rows[0] += len(samples)
        return _constant(samples)

    def high(samples: FloatArray) -> DesignEvaluation:
        """Count high-fidelity rows and return the satisfied deficit -1."""
        leaf_rows[1] += len(samples)
        return _constant(samples)

    base = MultiFidelityEvaluator(
        low,
        high,
        lambda samples, evaluation: np.ones(len(samples), dtype=bool),
    )
    if nested:
        base = CompensationEvaluator(
            base,
            [True, False],
            [0, 0],
            [1, 1],
            accept_full_space_sample=True,
            use_b_space_center=False,
            use_closest_evaluated=False,
        )
    output = (
        CompensationEvaluator(
            base,
            [True, False],
            [0, 0],
            [1, 1],
            use_closest_evaluated=False,
        )
        .evaluate(np.array([[0.2], [0.8]]))
        .metadata
    )
    np.testing.assert_array_equal(output.number_of_evaluations, [1, 1])
    assert leaf_rows == [2, 2]


def test_custom_score_sign_does_not_turn_violation_into_accepted_witness() -> None:
    """A negative custom score does not cache a violating design as an accepted witness."""

    def negative_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return the negative deficit sum, so violating rows get negative scores."""
        del weights
        return -np.sum(deficits, axis=1)

    evaluator = _compensation(
        _quadratic,
        maximum_optimizations=0,
        scoring=CompensationScoring(score_bad=negative_bad),
        append_new_closest=True,
        save_performance_score_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-1.04], atol=1e-12)
    assert evaluator.precomputed_optimal_sample is None


def test_satisfying_incumbent_precedes_custom_score_of_violating_solver_candidate() -> None:
    """A satisfying start survives a violating solver result with a preferred custom score."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit B - 0.5: B = 0.2 has the margin -0.3, and B = 0.9 violates by 0.4."""
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def good_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Give every satisfying row the score 10."""
        del weights
        return np.full(len(deficits), 10.0)

    def bad_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Give every violating row the smaller score -10."""
        del weights
        return np.full(len(deficits), -10.0)

    def solver(
        evaluate_b: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Return the violating B = 0.9, even though the start satisfies."""
        del initial, lower, upper
        design = np.array([0.9])
        return CompensationOptimizationStep(design, evaluate_b(design), -10.0)

    result = _compensation(
        base,
        optimizer=solver,
        do_not_optimize_if_initial_is_valid=False,
        scoring=CompensationScoring(score_good=good_score, score_bad=bad_score),
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.performance_deficit, [[-0.3]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [10], atol=1e-12)


def test_compensation_scoring_keeps_inactive_requirement_neutral() -> None:
    """Weighting an inactive requirement does not change the finite score margin."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return the performance deficits [-4, -inf] and the physical deficit -inf."""
        return DesignEvaluation(
            np.tile([-4, -np.inf], (len(samples), 1)), np.full((len(samples), 1), -np.inf)
        )

    result = _compensation(
        good,
        scoring=CompensationScoring(performance_deficit_weight=np.array([1, 3])),
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-4], atol=1e-12)
    assert np.all(np.isneginf(result.physical_feasibility_deficit))


def test_compensation_cannot_accept_rejected_performance_without_physical_columns() -> None:
    """Performance rejection without physical columns never becomes an accepted witness."""
    evaluator = CompensationEvaluator(
        lambda rows: DesignEvaluation(np.full((len(rows), 1), np.inf), np.empty((len(rows), 0))),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        maximum_optimizations=0,
        save_performance_score_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    assert result.model_rejected[0]
    assert np.isposinf(result.metadata.performance_score_optimal[0])


def test_compensation_orders_and_optimizes_b_space() -> None:
    """Path ordering keeps each fixed A row paired with its optimized B result and records."""

    class FullEvaluator:
        """Require A + B = 1 within 1e-8 and B <= 1, with the designs as metadata."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |A + B - 1| - 1e-8 and B - 1, with a copy of the designs as metadata."""
            target = samples[:, 0] + samples[:, 1] - 1.0
            performance = np.abs(target)[:, None] - 1e-8
            physical = (samples[:, 1] - 1.0)[:, None]
            return DesignEvaluation(performance, physical, samples.copy())

    calls: list[np.ndarray] = []

    def optimizer(
        evaluate_b_space: Callable[[NDArray[np.float64]], DesignEvaluation],
        initial_design: NDArray[np.float64],
        lower_bound: NDArray[np.float64],
        upper_bound: NDArray[np.float64],
        **_: object,
    ) -> CompensationOptimizationStep:
        """Evaluate the fixed proposal B = 1 and return it with the marker 'ok'."""
        del initial_design, lower_bound, upper_bound
        calls.append(np.array([1.0]))
        evaluation = evaluate_b_space(np.array([1.0]))
        _, score = deficit_to_label_score(evaluation.performance_deficit)
        return CompensationOptimizationStep(np.array([1.0]), evaluation, float(score[0]), "ok")

    evaluator = CompensationEvaluator(
        FullEvaluator(),
        np.array([True, False]),
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        b_space_initial_design=np.array([0.0]),
        optimizer=optimizer,
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        maximum_optimizations=1,
        append_new_closest=True,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        save_optimization_method_output=True,
        save_base_evaluation_records_optimization=True,
        save_base_evaluation_metadata_optimal=True,
        save_number_initial_evaluations=True,
    )
    result = evaluator.evaluate(np.array([[0.0], [0.5]]))
    assert result.performance_deficit.shape == (2, 1)
    # B = 1 makes A = 0 satisfy A + B = 1, and A = 0.5 keeps a deficit near 0.5.
    # One attempt per row bounds the work, so not every row is satisfied.
    np.testing.assert_allclose(
        result.performance_deficit[:, 0], [-1e-8, 0.5 - 1e-8], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.physical_feasibility_deficit[:, 0], [0.0, 0.0], rtol=0, atol=1e-12
    )
    assert len(calls) == 2
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    assert result.metadata.samples[0].optimizer_outputs == ("ok",)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1])
    assert result.metadata.b_space_optimal.shape == (2, 1)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[1.0], [1.0]], rtol=0, atol=1e-12)
    assert result.metadata.performance_score_optimal.shape == (2,)
    assert result.metadata.number_initial_evaluations.shape == (2,)
    assert len(result.metadata.base_evaluation_metadata_optimal) == 2
    records = result.metadata.base_evaluation_records_optimization
    assert records is not None
    for sample_index, refinements in enumerate(records):
        assert len(refinements) == 1
        evidence = refinements[0]
        np.testing.assert_allclose(evidence.design, [0.5 * sample_index, 1.0])
        np.testing.assert_allclose(
            evidence.performance_deficit,
            result.performance_deficit[sample_index : sample_index + 1],
        )
        np.testing.assert_allclose(
            evidence.physical_feasibility_deficit,
            result.physical_feasibility_deficit[sample_index : sample_index + 1],
        )
        np.testing.assert_array_equal(
            evidence.evaluation_metadata,
            result.metadata.base_evaluation_metadata_optimal[sample_index],
        )
    assert evaluator.precomputed_optimal_sample is not None
    assert evaluator.precomputed_optimal_sample.shape == (1, 2)


def test_compensation_passes_scoring_repeats_and_optimizer_options() -> None:
    """The optimizer receives the evaluator scoring, repeat policy, and its own options."""

    class FullEvaluator:
        """Require B <= 0.25 and keep a copy of the designs as metadata."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit B - 0.25, with a copy of the designs as metadata."""
            return DesignEvaluation(
                (samples[:, 1] - 0.25)[:, None],
                np.empty((samples.shape[0], 0)),
                samples.copy(),
            )

    calls: list[tuple[int, CompensationScoring, bool]] = []
    scoring = CompensationScoring(performance_deficit_weight=np.array([2.0]))

    def optimizer(
        evaluate_b_space: Callable[[NDArray[np.float64]], DesignEvaluation],
        initial_design: NDArray[np.float64],
        lower_bound: NDArray[np.float64],
        upper_bound: NDArray[np.float64],
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
        marker: int,
    ) -> CompensationOptimizationStep:
        """Record the received options, then evaluate the boundary B = 0.25."""
        del initial_design, lower_bound, upper_bound
        calls.append((marker, scoring, noisy_repeats))
        design = np.array([0.25])
        evaluated = evaluate_b_space(design)
        return CompensationOptimizationStep(design, evaluated, -0.0, marker)

    evaluator = CompensationEvaluator(
        FullEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        b_space_initial_design=np.array([0.8]),
        optimizer=optimizer,
        optimizer_options={"marker": 31},
        scoring=scoring,
        noisy_repeats=True,
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        maximum_optimizations=1,
        save_optimization_method_output=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    assert calls == [(31, scoring, True)]
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    assert result.metadata.samples[0].optimizer_outputs == (31,)
    # Optimizer options cannot also set the two values that the evaluator passes.
    for name in ("scoring", "noisy_repeats"):
        with pytest.raises(ValueError, match=name):
            CompensationEvaluator(
                FullEvaluator(),
                np.array([True, False]),
                np.zeros(2),
                np.ones(2),
                optimizer=optimizer,
                optimizer_options={"marker": 31, name: None},
            )


@pytest.mark.parametrize("wrapping", ["plain", "partial", "lambda"])
def test_compensation_optimizer_wrappers_use_evaluator_scoring(wrapping: str) -> None:
    """Plain, partial, and lambda optimizer wrappers all use the evaluator scoring."""

    def model(samples: FloatArray) -> DesignEvaluation:
        """Return the deficits 1 + (B - 0.2)**2 and 1 + (B - 0.8)**2."""
        b = samples[:, 1]
        return DesignEvaluation(
            np.column_stack((1 + (b - 0.2) ** 2, 1 + (b - 0.8) ** 2)),
            np.empty((len(samples), 0)),
        )

    def second_column(deficits: FloatArray, weights: FloatArray | None) -> FloatArray:
        """Score each row by its second performance deficit."""
        del weights
        return deficits[:, 1]

    optimizer = {
        "plain": scipy_compensation_optimizer,
        # The partial binds its own scoring and repeat policy; the evaluator values replace them.
        "partial": partial(
            partial(scipy_compensation_optimizer, method="SLSQP"),
            scoring=CompensationScoring(),
            noisy_repeats=True,
        ),
        "lambda": lambda *args, **kwargs: scipy_compensation_optimizer(*args, **kwargs),
    }[wrapping]
    evaluated = CompensationEvaluator(
        model,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=[0.1],
        use_b_space_center=False,
        use_closest_evaluated=False,
        maximum_optimizations=1,
        do_not_optimize_if_initial_is_valid=False,
        optimizer=optimizer,
        scoring=CompensationScoring(score_bad=second_column),
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    # The second-column score alone has its minimum at B = 0.8.
    assert evaluated.metadata.b_space_optimal[0, 0] == pytest.approx(0.8, abs=1e-6)
    assert evaluated.performance_deficit[0, 1] == pytest.approx(1.0, abs=1e-10)


def test_builtin_compensation_optimizer_uses_configured_score_and_neutral_constraints() -> None:
    """The built-in optimizer uses the custom score and ignores an inactive constraint."""

    def evaluation(b_design: np.ndarray) -> DesignEvaluation:
        """Return the deficit (B - 0.3)**2 + 1 and an inactive physical deficit."""
        return DesignEvaluation([[(b_design[0] - 0.3) ** 2 + 1]], [[-np.inf]])

    def score_bad(deficits: np.ndarray, weights: np.ndarray, scale: float) -> np.ndarray:
        """Multiply the first deficit by the scale option."""
        del weights
        return deficits[:, 0] * scale

    result = scipy_compensation_optimizer(
        evaluation,
        np.array([0.8]),
        np.array([0]),
        np.array([1]),
        scoring=CompensationScoring(score_bad=score_bad, score_bad_options={"scale": 7.0}),
    )
    np.testing.assert_allclose(result.design, [0.3], atol=1e-6)
    # The minimum deficit 1 at B = 0.3, times the scale 7, gives the score 7.
    assert result.score == pytest.approx(7, abs=1e-8)


@pytest.mark.parametrize(("noisy", "expected_calls"), [(False, 1), (True, 6)])
def test_builtin_compensation_optimizer_evaluates_each_point_of_a_solve_once(
    noisy: bool, expected_calls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeatable solve evaluates a repeated point once; a noisy solve evaluates every query."""
    import scipy.optimize

    calls: list[FloatArray] = []

    def evaluation(b_design: FloatArray) -> DesignEvaluation:
        """Record the call and return one performance and one physical deficit."""
        calls.append(np.array(b_design, dtype=float))
        return DesignEvaluation([[0.0]], [[-1.0]])

    def repeating_solver(
        objective: Callable[[FloatArray], float],
        initial_design: FloatArray,
        **settings: object,
    ) -> scipy.optimize.OptimizeResult:
        """Query the objective twice and each constraint once at the start, then stop there."""
        objective(initial_design)
        objective(initial_design)
        constraints = settings["constraints"]
        assert isinstance(constraints, list)
        for constraint in constraints:
            constraint["fun"](initial_design)
        return scipy.optimize.OptimizeResult(x=initial_design, success=True)

    monkeypatch.setattr(scipy.optimize, "minimize", repeating_solver)
    scipy_compensation_optimizer(
        evaluation, np.array([0.5]), np.zeros(1), np.ones(1), noisy_repeats=noisy
    )
    # The six queries are the start, two objective calls, the physical and the rejection
    # constraints, and the final design, all at the same point.
    assert len(calls) == expected_calls


def test_scipy_compensation_returns_raw_rejection_evidence() -> None:
    """The SciPy optimizer returns the raw rejection evidence of a rejected design."""

    def rejected(point: np.ndarray) -> DesignEvaluation:
        """Return performance -1 and the physical rejection +inf for every point."""
        return DesignEvaluation([[-1.0]], [[np.inf]])

    result = scipy_compensation_optimizer(
        rejected,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        minimize_options={"maxiter": 1},
    )
    assert result.evaluation.model_rejected[0]
    assert np.isposinf(result.score)


def test_compensation_empty_schema_is_known_or_explicitly_unavailable() -> None:
    """An empty batch uses declared or observed deficit widths, and raises without them."""
    declared = _compensation(_constant, requirement_widths=(2, 1))
    result = declared.evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 2)
    assert result.physical_feasibility_deficit.shape == (0, 1)
    assert result.metadata.number_of_evaluations.shape == (0,)
    observed = _compensation(_constant)
    observed.evaluate(np.array([[0.5]]))
    assert observed.evaluate(np.empty((0, 1))).performance_deficit.shape == (0, 1)
    with pytest.raises(ValueError, match="requirement_widths"):
        _compensation(_constant).evaluate(np.empty((0, 1)))


def test_empty_compensation_batch_retains_unconditional_empty_counts() -> None:
    """An empty batch does no base work and returns empty counts."""

    def unexpected(samples: np.ndarray) -> Never:
        """Fail on any model evaluation."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    result = _compensation(unexpected, requirement_widths=(1, 0)).evaluate(np.empty((0, 1)))
    assert result.metadata.number_of_evaluations.shape == (0,)
    assert result.metadata.final_evaluation_source == ()


def test_compensation_retention_controls_absent_and_empty_metadata() -> None:
    """Disabled metadata is None; enabled metadata keeps empty axes for an empty batch."""

    evaluator = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        requirement_widths=(1, 0),
    )
    result = evaluator.evaluate(np.zeros((0, 1)))
    assert result.performance_deficit.shape == (0, 1)
    assert result.physical_feasibility_deficit.shape == (0, 0)
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    assert result.metadata.a_space_path_order is None
    assert result.metadata.b_space_optimal is None
    assert result.metadata.number_initial_evaluations is None
    assert result.metadata.samples == ()

    retained = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        save_a_space_path_order=True,
        save_b_space_optimal=True,
        save_optimization_method_output=True,
        save_number_initial_evaluations=True,
        requirement_widths=(1, 0),
    ).evaluate(np.zeros((0, 1)))
    assert retained.performance_deficit.shape == (0, 1)
    assert retained.physical_feasibility_deficit.shape == (0, 0)
    assert isinstance(retained.metadata, CompensationEvaluationMetadata)
    assert retained.metadata.a_space_path_order.shape == (0,)
    assert retained.metadata.b_space_optimal.shape == (0, 1)
    assert retained.metadata.optimization_method_output == ()
    assert retained.metadata.number_initial_evaluations.shape == (0,)

    one_field = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.0]]))
    assert isinstance(one_field.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(one_field.metadata.b_space_optimal, [[0.0]])
    assert one_field.metadata.performance_score_optimal is None
    assert one_field.metadata.optimization_method_output is None
    assert one_field.metadata.base_evaluation_metadata_optimal is None
    assert one_field.metadata.number_initial_evaluations is None


def test_path_ordering_rejects_all_starts_above_the_configured_cap() -> None:
    """An all-start path search raises when the row count exceeds the start cap."""
    # a_space_order_starts=None asks for a path from each of the three rows; the cap is two.
    with pytest.raises(ValueError, match="limit"):
        CompensationEvaluator(
            _constant,
            [True, True, False],
            [0, 0, 0],
            [4, 1, 1],
            use_closest_evaluated=False,
            a_space_order_starts=None,
            maximum_a_space_path_starts=2,
        ).evaluate(np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]))


def test_path_distances_match_calculated_collinear_segments() -> None:
    """Path distances equal the normalized segment lengths of collinear rows."""
    result = CompensationEvaluator(
        _constant,
        [True, True, False],
        [0, 0, 0],
        [4, 1, 1],
        use_closest_evaluated=False,
        a_space_order_starts=3,
        maximum_a_space_path_starts=3,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
    ).evaluate(np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]))
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
    # Unit-range scaling maps 0, 1, and 4 to 0, 0.25, and 1; the second coordinate stays 0.
    np.testing.assert_allclose(
        np.sort(result.metadata.a_space_path_distance), [0.0, 0.25, 0.75], rtol=1e-12, atol=1e-12
    )


def test_compensation_path_search_honors_starts_and_distance_options() -> None:
    """A path search from every start, with Minkowski p = 2, shortens the worst segment."""
    samples = np.array([[8.0, 7.0], [9.0, 1.0], [8.0, 0.0], [5.0, 2.0], [2.0, 6.0]])
    # Minkowski with p = 2 is the Euclidean metric.
    # Each distance is the length of the segment that enters its row.
    paths = []
    for passes, metric in (
        (1, {}),
        (None, {"a_space_distance_metric": "minkowski", "a_space_distance_options": {"p": 2.0}}),
    ):
        output = (
            CompensationEvaluator(
                _constant,
                [True, True, False],
                [0, 0, 0],
                [10, 10, 1],
                use_closest_evaluated=False,
                a_space_order_starts=passes,
                a_space_normalize_dimensions=False,
                save_a_space_path_order=True,
                save_a_space_path_distance=True,
                **metric,
            )
            .evaluate(samples)
            .metadata
        )
        order, distance = output.a_space_path_order, output.a_space_path_distance
        assert set(order) == set(range(len(samples)))
        assert distance[0] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            distance[1:],
            np.linalg.norm(np.diff(samples[order], axis=0), axis=1),
            rtol=0,
            atol=1e-12,
        )
        paths.append(distance)
    one_start, all_starts = paths
    assert np.max(all_starts) == pytest.approx(np.sqrt(37.0), abs=1e-12)
    assert np.max(all_starts) < np.max(one_start)


def test_compensation_path_accepts_a_one_row_distance_output_buffer() -> None:
    """A one-row distance output buffer gives the nearest-neighbor path without an error."""
    output = (
        CompensationEvaluator(
            _constant,
            [True, False],
            [0, 0],
            [1, 1],
            use_closest_evaluated=False,
            a_space_normalize_dimensions=False,
            a_space_distance_options={"out": np.empty((1, 3))},
            save_a_space_path_order=True,
            save_a_space_path_distance=True,
        )
        .evaluate(np.array([[0.0], [0.4], [1.0]]))
        .metadata
    )
    np.testing.assert_array_equal(output.a_space_path_order, [0, 1, 2])
    # The collinear rows 0, 0.4, and 1 give the segment lengths 0.4 and 0.6.
    np.testing.assert_allclose(output.a_space_path_distance, [0.0, 0.4, 0.6], rtol=0, atol=1e-12)


def test_full_space_rows_keep_paired_starts_during_path_ordering() -> None:
    """Path ordering keeps each full-space B start paired with its A row."""

    class PairedEvaluator:
        """Encode both coordinates in a satisfied deficit to detect mismatched starts."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the satisfied deficit -(1 + A + B) for each row."""
            return DesignEvaluation(
                -(1 + samples[:, :1] + samples[:, 1:2]),
                np.empty((samples.shape[0], 0)),
            )

    base = PairedEvaluator()
    full_samples = np.array([[0.9, 0.2], [0.1, 0.4], [0.5, 0.6]])
    result = CompensationEvaluator(
        base,
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        accept_full_space_sample=True,
        use_sample_current=True,
        use_given_initial=False,
        use_b_space_center=False,
        use_closest_evaluated=False,
        save_a_space_path_order=True,
        save_b_space_optimal=True,
    ).evaluate(full_samples)
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
    np.testing.assert_allclose(result.metadata.b_space_optimal[:, 0], full_samples[:, 1])
    np.testing.assert_allclose(result.performance_deficit, [[-2.1], [-1.5], [-2.1]], atol=1e-12)


def test_compensation_path_uses_one_pooled_scale_for_all_segments() -> None:
    """Path distances use one pooled metric scale for all segments."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return the satisfied deficit -1 for each design."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    samples = np.array([[0, 0], [1, 100], [2, 100], [3, 0]], dtype=float)
    evaluator = CompensationEvaluator(
        good,
        [True, True, False],
        [0, 0, 0],
        [3, 100, 1],
        use_closest_evaluated=False,
        a_space_distance_metric="seuclidean",
        a_space_normalize_dimensions=False,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
    )
    result = evaluator.evaluate(samples)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2, 3])
    # The pooled sample variances are 5/3 and 10000/3; the segment squared
    # distances are respectively 3.6, .6, and 3.6.
    np.testing.assert_allclose(
        np.sort(result.metadata.a_space_path_distance),
        [0, 0.7745966692414834, 1.8973665961010275, 1.8973665961010275],
        atol=1e-12,
    )


def test_compensation_scaled_metric_singularity_requires_an_explicit_metric() -> None:
    """A singular pooled metric raises; an explicit Euclidean metric then orders the rows."""
    samples = np.array([[0.4], [0.4]])
    with pytest.raises(ValueError, match="singular pooled variance"):
        _compensation(
            _quadratic, maximum_optimizations=0, a_space_distance_metric="seuclidean"
        ).evaluate(samples)
    result = _compensation(
        _quadratic,
        maximum_optimizations=0,
        a_space_distance_metric="euclidean",
        save_a_space_path_distance=True,
    ).evaluate(samples)
    np.testing.assert_allclose(result.metadata.a_space_path_distance, [0, 0], atol=1e-12)


@pytest.mark.parametrize(
    ("valid", "limit", "reason", "refinements", "skipped_refinements"),
    [
        (True, None, "valid_start", 0, 2),
        (False, 1, "refinement_limit", 1, 1),
        (False, None, "starts_exhausted", 2, 0),
    ],
)
def test_compensation_rows_report_termination_and_work_counts(
    valid: bool, limit: int | None, reason: str, refinements: int, skipped_refinements: int
) -> None:
    """Each A-space row reports its termination reason and its attempted and skipped counts."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit -1 when valid is true, otherwise 1."""
        value = -1.0 if valid else 1.0
        return DesignEvaluation(np.full((len(samples), 1), value), np.empty((len(samples), 0)))

    def optimizer(
        evaluate: Callable[[FloatArray], DesignEvaluation],
        design: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Return the start design as a refinement that finds nothing better."""
        del lower, upper, noisy_repeats
        evaluation = evaluate(design)
        return CompensationOptimizationStep(design, evaluation, scoring.score(evaluation))

    evaluator = _compensation(
        base,
        additional_initial_designs=np.array([[0.7]]),
        use_additional_initial=True,
        optimizer=optimizer,
        maximum_optimizations=limit,
    )
    metadata = evaluator.evaluate(np.array([[0.5]])).metadata
    assert isinstance(metadata, CompensationEvaluationMetadata)
    assert metadata.termination == (reason,)
    assert metadata.attempted_starts.tolist() == [1 if valid else 2]
    assert metadata.skipped_starts.tolist() == [1 if valid else 0]
    assert metadata.attempted_refinements.tolist() == [refinements]
    assert metadata.skipped_refinements.tolist() == [skipped_refinements]
