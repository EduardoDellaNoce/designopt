"""Test the compensation evaluator and its optimizer adapter.

Compensation splits each design into fixed A-space coordinates and adjustable B-space coordinates.
For each A-space row, the evaluator searches B space for a design that satisfies the
requirements. A path order sets the sequence in which the A-space rows are processed.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core import DesignEvaluation, deficit_to_label_score
from designopt.core.arrays import FloatArray
from designopt.sso import (
    CompensationEvaluationOutput,
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationScoring,
    ModelWorkLimitError,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    scipy_compensation_optimizer,
)


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Create aligned constant deficit columns."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _constant(samples: np.ndarray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _quadratic(samples: np.ndarray) -> DesignEvaluation:
    """Return the literal quadratic deficit with a neutral requirement."""
    performance = np.column_stack((samples[:, 1] ** 2 + 1, np.full(len(samples), -np.inf)))
    return DesignEvaluation(performance, np.empty((len(samples), 0)))


def _compensation(base: object, **options: object) -> CompensationEvaluator:
    """Keep coordinate zero fixed in A space and adjust coordinate one in B space.

    The B-space search starts at the literal 0.2. The Boolean role mask selects fixed A coordinates.
    """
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
    """Full-design bounds, initial design, and components split into A/B space.

    A-space columns zero and two remain fixed by the caller.
    B-space column one can change within its bounds.
    Its compensation search starts at the supplied value.
    The Boolean mask assigns these coordinate roles before checking their independent inputs.
    """

    class CountingEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    """A-space conversion discards B-space columns and emptied components."""

    class CountingEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
def test_compensation_rejects_invalid_initial_data(option: str, value: object) -> None:
    """Invalid initial numerical state fails before any model computation."""
    options: dict[str, Any] = {option: value}
    with pytest.raises(ValueError, match=option):
        CompensationEvaluator(_Deficits(), [True, False], [0, 0], [1, 1], **options)


@pytest.mark.parametrize("source", ["given", "additional", "cached", "current"])
def test_compensation_rejects_outside_starts(source: str) -> None:
    """Every start source rejects outside B values instead of silently clipping."""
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
    """Full-design domains constrain caller-fixed A coordinates in either input form.

    A remains fixed by the caller.
    B can change during compensation, but cannot admit an outside A row.
    """

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if an outside A row reaches the expensive model boundary."""
        raise AssertionError("base work for outside A")

    evaluator = _compensation(unexpected, accept_full_space_sample=full_input)
    rows = [[1.01, 0.2]] if full_input else [[1.01]]
    with pytest.raises(ValueError, match="A-space"):
        evaluator.evaluate(np.asarray(rows))


def test_compensation_accepts_exact_a_boundaries_and_b_only_domain() -> None:
    """Inclusive full A boundaries and undeclared A bounds use deliberate policies."""
    result = _compensation(_constant).evaluate(np.array([[0.0], [1.0]]))
    assert np.all(result.performance_deficit < 0)
    b_only = CompensationEvaluator(_constant, [True, False], [0.2], [0.2])
    assert np.all(b_only.evaluate(np.array([[100.0]])).performance_deficit < 0)


def test_b_only_bounds_keep_a_domain_unavailable_and_support_fixed_b() -> None:
    """An unrelated A domain is optional, and fixed B coordinates are usable."""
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
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)


def test_compensation_full_space_requires_opt_in() -> None:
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
    """Use a finite affine midpoint even when naive bound sums or spans overflow."""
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
    """Disabling every initial-design source rejects compensation work."""

    class TargetEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    """Full-row B values and configured B starts can be enabled separately.

    A is the caller-fixed coordinate. B is the coordinate adjusted during compensation.
    """

    class TargetEvaluator:
        def __init__(self, target: float) -> None:
            self.target = target

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    assert isinstance(sample.metadata, CompensationEvaluationOutput)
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
    assert isinstance(given.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(given.metadata.b_space_optimal, [[0.7]])
    np.testing.assert_array_equal(given.metadata.number_initial_evaluations, [1])


def test_precomputed_nearest_start_retains_target_and_count() -> None:
    """Nearest precomputed B witnesses avoid unnecessary initial work."""

    class TargetEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    assert isinstance(cached.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(cached.metadata.b_space_optimal, [[0.1]])
    np.testing.assert_array_equal(cached.metadata.number_initial_evaluations, [1])


def test_additional_start_flag_is_independent_and_accepted_initials_cache_with_bound() -> None:
    """Start disabling and bounded accepted-witness reuse have independent controls."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfying literal requirement."""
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
    np.testing.assert_allclose(evaluator.precomputed_optimal_sample[:, 1], 0.2, atol=1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] >= 0.1 - 1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] <= 0.5 + 1e-12)


def _b_target(target: float) -> Callable[[np.ndarray], DesignEvaluation]:
    """Return a base evaluator that is satisfied only at the B value ``target``."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit |B - target| - 1e-8 for each full design row."""
        deficit = np.abs(samples[:, -1] - target) - 1e-8
        return DesignEvaluation(deficit[:, None], np.empty((len(samples), 0)))

    return evaluate


@pytest.mark.parametrize("normalize, expected", [(True, 0.1), (False, 0.9)])
def test_nearby_witness_distance_uses_normalized_a_coordinates(
    normalize: bool, expected: float
) -> None:
    """In the A box [0, 100] x [0, 1], the witness A = (10, 0) is nearest to the query (0, 0).

    Unit coordinates give the distances 0.1 to (10, 0) and 0.9 to (0, 0.9). Physical
    coordinates give 10 and 0.9, so the witness (0, 0.9) would win. One witness start and no
    solver run make the first start the returned design.
    """
    result = CompensationEvaluator(
        _b_target(0.1),
        [True, True, False],
        [0, 0, 0],
        [100, 1, 1],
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
    """The ``seuclidean`` and ``mahalanobis`` statistics come from the stored witnesses.

    This is an anisotropic case: the spread differs between the A-space axes. The four
    witnesses spread 0.41
    along the first A axis and 0.057 along the second. From the query A = (0.5, 0.5), the
    witness (0.5, 0.58) is 0.08 away and the witness (0.6, 0.5) is 0.1 away, so Euclidean
    distance selects the late value 0.1. Scaled by the witness spread, these distances are
    1.40 and 0.24 standard deviations (Mahalanobis: 1.91 and 0.33), so both scaled metrics
    select 0.9. The other batch rows (0.4, 0) and (0.7, 1) widen the second-axis spread. If
    the statistics came from the batch and the witnesses together, the scaled distances
    would be about 0.27 and 0.33 (Mahalanobis: 0.30 and 0.35), and the scaled metrics would
    also select 0.1.
    """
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
    assert isinstance(result.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(result.metadata.b_space_optimal[0], [expected], atol=0)


def test_additional_start_precedes_the_b_space_center() -> None:
    """With the deficit -B on B in [0, 1], both the additional start 0.75 and the center 0.5
    satisfy the requirement. The first satisfying start stops the search, and the additional
    start comes before the generic center.
    """

    def negative_b(samples: np.ndarray) -> DesignEvaluation:
        """Return the satisfied deficit -B for each full design row."""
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
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.75]], atol=0)
    np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [1])


def test_default_store_keeps_every_supplied_witness_and_a_cap_acts_after_the_call() -> None:
    """The default keeps all 1025 supplied rows, one more than the former 1024-row cap.

    With ``maximum_cached_designs=0``, the supplied witness still supplies the satisfying
    start B = 0.1 during the call. The cap empties only the store persisted after the call.
    """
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
    result = evaluator.evaluate(np.array([[0.05]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.1]], atol=0)
    assert evaluator.precomputed_optimal_sample is None


@pytest.mark.parametrize("noisy, expected", [(False, 1), (True, 3)])
def test_compensation_repeat_policy_counts_actual_initial_work(noisy: bool, expected: int) -> None:
    """Repeatable starts deduplicate while explicit noisy repeats remain work."""
    result = _compensation(
        _quadratic,
        additional_initial_designs=np.array([[0.2], [0.2]]),
        noisy_repeats=noisy,
        maximum_optimizations=0,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [expected])


def test_zero_optimization_budget_returns_best_initial_design() -> None:
    """A zero optimizer budget still evaluates and selects all initial starts."""

    class ScoreEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    assert isinstance(result.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(result.performance_deficit, [[1.04]])
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04])
    np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [2])


def test_physical_feasibility_precedes_performance_score() -> None:
    """A feasible candidate wins over an infeasible lower-score candidate."""

    class FeasibilityEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    assert isinstance(result.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
    np.testing.assert_allclose(result.performance_deficit, [[1.0]])
    np.testing.assert_allclose(result.physical_feasibility_deficit, [[-0.3]])


def test_best_unsuccessful_optimization_is_retained() -> None:
    """The best unsuccessful optimization retains the smaller literal deficit."""

    class ScoreEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
        skip_optimization_if_feasible=False,
        maximum_optimizations=2,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(optimized.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(optimized.metadata.b_space_optimal, [[0.2]])


def test_compensation_preserves_better_initial_design_after_failed_solver() -> None:
    """A worse unsuccessful solver proposal cannot replace a feasible best result so far."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Make zero B feasible and unit B violating."""
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def worse(
        evaluate_b: Callable[[np.ndarray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **options: object,
    ) -> CompensationOptimizationStep:
        """Return a bounded but inferior candidate with failure diagnostics."""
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
        skip_optimization_if_feasible=False,
        optimizer=worse,
        save_b_space_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    np.testing.assert_allclose(result.performance_deficit, [[-0.5]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.0]], atol=1e-12)


def test_compensation_verifies_stale_solver_evidence_and_counts_every_row() -> None:
    """A false solver witness cannot replace the better analytically known start."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record actual base rows and return the quadratic controlled test example."""
        observed.extend(samples.copy())
        return _quadratic(samples)

    def dishonest(
        evaluate_b: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Supply stale good evidence without evaluating the claimed candidate."""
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
    """Actual row accounting includes solver work while owned verification reuses evidence."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Count each supplied design row."""
        observed.extend(samples.copy())
        return _quadratic(samples)

    def solver(
        evaluate_b: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Perform several model queries independently of built-in Python solver counts."""
        del initial, lower, upper
        evaluate_b(np.array([0.7]))
        result = evaluate_b(np.array([0.1]))
        return CompensationOptimizationStep(np.array([0.1]), result, 999)

    result = _compensation(base, optimizer=solver).evaluate(np.array([[0.4], [0.5]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [3, 3])
    assert sum(result.metadata.number_of_evaluations) == len(observed)
    assert result.metadata.optimization_method_output is None
    assert result.metadata.final_evaluation_source == ("verified", "verified")
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.01, 1.01], atol=1e-12)


def test_compensation_reuses_known_successful_solver_design_without_new_model_work() -> None:
    """Owned successful evaluation evidence is reused for final result verification."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record actual rows and satisfy the known compensated design."""
        observed.extend(samples.copy())
        return _constant(samples)

    def solver(
        callback: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        scoring: object,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Return already evaluated successful evidence for the identical design."""
        result = callback(initial)
        return CompensationOptimizationStep(initial, result, -1)

    result = _compensation(
        base, optimizer=solver, skip_optimization_if_feasible=False, model_work=ModelWorkPolicy(1)
    ).evaluate(np.array([[0.5]]))
    assert len(observed) == 1
    assert result.metadata.model_work.total_rows == 1
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1])


def test_compensation_work_cap_covers_initial_and_solver_trials() -> None:
    """Every actual compensation model row consumes the same operation budget."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record model rows and supply a positive requirement."""
        observed.extend(samples.copy())
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def solver(
        callback: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        scoring: object,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Try another B design after the known initial trial."""
        callback(np.array([0.4]))
        callback(np.array([0.6]))
        raise AssertionError("third actual row must be rejected")

    with pytest.raises(ModelWorkLimitError) as caught:
        _compensation(base, optimizer=solver, model_work=ModelWorkPolicy(2)).evaluate(
            np.array([[0.5]])
        )
    assert len(observed) == 2
    assert caught.value.summary.base_rows == 2


@pytest.mark.parametrize("nested", [False, True])
def test_compensation_attributes_actual_nested_leaf_rows(nested: bool) -> None:
    """Low and high models each submit one leaf row for every compensated A design."""
    leaf_rows = [0, 0]

    def low(samples: FloatArray) -> DesignEvaluation:
        """Record independent low-fidelity work at the leaf boundary."""
        leaf_rows[0] += len(samples)
        return _constant(samples)

    def high(samples: FloatArray) -> DesignEvaluation:
        """Record independent high-fidelity work at the leaf boundary."""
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
    np.testing.assert_array_equal(output.number_of_evaluations, [2, 2])
    assert output.model_work.total_rows == 4
    assert sum(leaf_rows) == output.model_work.total_rows


def test_nested_leaf_work_still_stops_before_global_budget_is_exceeded() -> None:
    """The fourth leaf submission cannot run under a three-row shared allowance."""
    observed = []

    def leaf(samples: FloatArray) -> DesignEvaluation:
        """Record admitted model rows independently of shared budget metadata."""
        observed.append(len(samples))
        return _constant(samples)

    base = MultiFidelityEvaluator(
        leaf,
        leaf,
        lambda samples, evaluation: np.ones(len(samples), dtype=bool),
    )
    evaluator = CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        use_closest_evaluated=False,
        model_work=ModelWorkPolicy(maximum_rows=3),
    )
    with pytest.raises(ModelWorkLimitError):
        evaluator.evaluate(np.array([[0.2], [0.8]]))
    assert sum(observed) == 3


def test_custom_score_sign_does_not_turn_violation_into_accepted_witness() -> None:
    """Custom ranking scores never serve as performance satisfaction labels."""

    def negative_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return negative scores for violating candidates on purpose."""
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
    """A full satisfying witness survives a numerically preferred violating result."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Give the initial B=.2 margin-.3 and the solver B=.9 violation.4."""
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def good_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Assign an arbitrary positive score to satisfying rows."""
        del weights
        return np.full(len(deficits), 10.0)

    def bad_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Assign a smaller arbitrary score to violating rows."""
        del weights
        return np.full(len(deficits), -10.0)

    def solver(
        evaluate_b: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Force a bounded violating candidate despite the good initial witness."""
        del initial, lower, upper
        design = np.array([0.9])
        return CompensationOptimizationStep(design, evaluate_b(design), -10.0)

    result = _compensation(
        base,
        optimizer=solver,
        skip_optimization_if_feasible=False,
        scoring=CompensationScoring(score_good=good_score, score_bad=bad_score),
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.performance_deficit, [[-0.3]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [10], atol=1e-12)


def test_compensation_scoring_keeps_inactive_requirement_neutral() -> None:
    """Weighting an inactive requirement does not alter the finite good margin."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return one literal good margin and one inactive requirement."""
        return DesignEvaluation(
            np.tile([-4, -np.inf], (len(samples), 1)), np.full((len(samples), 1), -np.inf)
        )

    result = _compensation(
        good,
        scoring=CompensationScoring(performance_weight=np.array([1, 3])),
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-4], atol=1e-12)
    assert np.all(np.isneginf(result.physical_feasibility_deficit))


def test_compensation_cannot_accept_rejected_performance_without_physical_columns() -> None:
    """Explicit performance rejection never becomes a compensation witness."""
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
    """Keep caller-fixed A rows paired with their adjusted B-space result.

    The controlled optimizer returns B = 1. A = 0 then satisfies A + B = 1;
    A = 0.5 retains a deficit near 0.5. One attempt per row bounds the work,
    so returned compensation need not satisfy every row.
    """

    class FullEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
        skip_optimization_if_feasible=False,
        maximum_optimizations=1,
        append_new_closest=True,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        save_optimization_method_output=True,
        save_base_evaluator_output_optimization=True,
        save_base_evaluator_output_optimal=True,
        save_number_initial_evaluations=True,
    )
    result = evaluator.evaluate(np.array([[0.0], [0.5]]))
    assert result.performance_deficit.shape == (2, 1)
    np.testing.assert_allclose(
        result.performance_deficit[:, 0], [-1e-8, 0.5 - 1e-8], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.physical_feasibility_deficit[:, 0], [0.0, 0.0], rtol=0, atol=1e-12
    )
    assert len(calls) == 2
    assert isinstance(result.metadata, CompensationEvaluationOutput)
    assert result.metadata.samples[0].optimizer_outputs == ("ok",)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1])
    assert result.metadata.b_space_optimal.shape == (2, 1)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[1.0], [1.0]], rtol=0, atol=1e-12)
    assert result.metadata.performance_score_optimal.shape == (2,)
    assert result.metadata.number_initial_evaluations.shape == (2,)
    assert len(result.metadata.base_evaluator_output_optimal) == 2
    assert evaluator.precomputed_optimal_sample is not None
    assert evaluator.precomputed_optimal_sample.shape == (1, 2)


def test_compensation_passes_scoring_repeats_and_optimizer_options() -> None:
    """Every optimizer receives the evaluator's scoring and repeat policy and its options.

    Bound options are preserved in the rich trace. Options cannot also set the two
    values that the evaluator passes.
    """

    class FullEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            return DesignEvaluation(
                (samples[:, 1] - 0.25)[:, None],
                np.empty((samples.shape[0], 0)),
                samples.copy(),
            )

    calls: list[tuple[int, CompensationScoring, bool]] = []
    scoring = CompensationScoring(performance_weight=np.array([2.0]))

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
        skip_optimization_if_feasible=False,
        maximum_optimizations=1,
        save_optimization_method_output=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    assert calls == [(31, scoring, True)]
    assert isinstance(result.metadata, CompensationEvaluationOutput)
    assert result.metadata.samples[0].optimizer_outputs == (31,)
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
    """The selected quadratic objective has its analytic minimum at B=0.8."""

    def model(samples: FloatArray) -> DesignEvaluation:
        """Return two positive quadratic performance deficits."""
        b = samples[:, 1]
        return DesignEvaluation(
            np.column_stack((1 + (b - 0.2) ** 2, 1 + (b - 0.8) ** 2)),
            np.empty((len(samples), 0)),
        )

    def second_column(deficits: FloatArray, weights: FloatArray | None) -> FloatArray:
        """Select the second physical objective without changing requirement signs."""
        del weights
        return deficits[:, 1]

    optimizer = {
        "plain": scipy_compensation_optimizer,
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
        skip_optimization_if_feasible=False,
        optimizer=optimizer,
        scoring=CompensationScoring(score_bad=second_column),
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert evaluated.metadata.b_space_optimal[0, 0] == pytest.approx(0.8, abs=1e-6)
    assert evaluated.performance_deficit[0, 1] == pytest.approx(1.0, abs=1e-10)


def test_builtin_compensation_optimizer_uses_configured_score_and_neutral_constraints() -> None:
    """Configured custom scoring finds the known bounded B optimum."""

    def evaluation(b_design: np.ndarray) -> DesignEvaluation:
        """Return a convex performance requirement and inactive physical requirement."""
        return DesignEvaluation([[(b_design[0] - 0.3) ** 2 + 1]], [[-np.inf]])

    def score_bad(deficits: np.ndarray, weights: np.ndarray, scale: float) -> np.ndarray:
        """Scale the model's literal one-requirement score."""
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
    assert result.score == pytest.approx(7, abs=1e-8)


def test_scipy_compensation_returns_raw_rejection_evidence() -> None:
    """Finite solver callbacks cannot hide a rejected selected design in returned evidence."""

    def rejected(point: np.ndarray) -> DesignEvaluation:
        """Return physically rejected model output at every bounded point."""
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
    """Empty work preserves declared or previously observed deficit widths."""
    declared = _compensation(_constant, requirement_widths=(2, 1))
    result = declared.evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 2)
    assert result.physical_feasibility_deficit.shape == (0, 1)
    assert result.metadata.number_of_evaluations.shape == (0,)
    assert result.metadata.model_work.total_rows == 0
    observed = _compensation(_constant)
    observed.evaluate(np.array([[0.5]]))
    assert observed.evaluate(np.empty((0, 1))).performance_deficit.shape == (0, 1)
    with pytest.raises(ValueError, match="requirement_widths"):
        _compensation(_constant).evaluate(np.empty((0, 1)))


def test_empty_compensation_batch_retains_unconditional_empty_counts() -> None:
    """No base work occurs for a processed empty input batch."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Reject any unintended model evaluation."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    result = _compensation(unexpected, requirement_widths=(1, 0)).evaluate(np.empty((0, 1)))
    assert result.metadata.number_of_evaluations.shape == (0,)
    assert result.metadata.final_evaluation_source == ()


def test_compensation_retention_controls_absent_and_empty_metadata() -> None:
    """Declared empty schemas retain axes while disabled metadata remains ``None``."""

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
    assert isinstance(result.metadata, CompensationEvaluationOutput)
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
    assert isinstance(retained.metadata, CompensationEvaluationOutput)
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
    assert isinstance(one_field.metadata, CompensationEvaluationOutput)
    np.testing.assert_allclose(one_field.metadata.b_space_optimal, [[0.0]])
    assert one_field.metadata.performance_score_optimal is None
    assert one_field.metadata.optimization_method_output is None
    assert one_field.metadata.base_evaluator_output_optimal is None
    assert one_field.metadata.number_initial_evaluations is None


def test_path_ordering_rejects_all_starts_above_the_configured_cap() -> None:
    """Three possible starting rows exceed the explicit two-start limit.

    ``a_space_order_passes=None`` requests a path search from every row. The cap bounds that
    repeated quadratic path work before any model evaluation.
    """
    with pytest.raises(ValueError, match="limit"):
        CompensationEvaluator(
            _constant,
            [True, True, False],
            [0, 0, 0],
            [4, 1, 1],
            use_closest_evaluated=False,
            a_space_order_passes=None,
            maximum_a_space_path_starts=2,
        ).evaluate(np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]))


def test_path_distances_match_calculated_collinear_segments() -> None:
    """Visit each point with normalized segment lengths zero, one quarter, and three quarters.

    Unit-range scaling turns the collinear coordinates 0, 1, and 4 into 0, 0.25, and 1. The
    constant second coordinate stays zero.
    """
    result = CompensationEvaluator(
        _constant,
        [True, True, False],
        [0, 0, 0],
        [4, 1, 1],
        use_closest_evaluated=False,
        a_space_order_passes=3,
        maximum_a_space_path_starts=3,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
    ).evaluate(np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]))
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
    np.testing.assert_allclose(
        np.sort(result.metadata.a_space_path_distance), [0.0, 0.25, 0.75], rtol=1e-12, atol=1e-12
    )


def test_compensation_path_search_honors_passes_and_distance_options() -> None:
    """Trying every start reduces the worst path segment to the analytic value sqrt(37).

    Each retained distance is the Euclidean length of the segment that enters its row in visit
    order. The Minkowski metric with p = 2 is the Euclidean metric.
    """
    samples = np.array([[8.0, 7.0], [9.0, 1.0], [8.0, 0.0], [5.0, 2.0], [2.0, 6.0]])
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
                a_space_order_passes=passes,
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


def test_full_space_rows_keep_paired_starts_during_path_ordering() -> None:
    """Path traversal changes evaluation order without mismatching adjusted B-space values.

    A-space values stay caller-fixed. Each B-space starting value stays paired with its A row.
    """

    class PairedEvaluator:
        """Encode both coordinates in a satisfying response to detect mismatched starts."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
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
    assert isinstance(result.metadata, CompensationEvaluationOutput)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
    np.testing.assert_allclose(result.metadata.b_space_optimal[:, 0], full_samples[:, 1])
    np.testing.assert_allclose(result.performance_deficit, [[-2.1], [-1.5], [-2.1]], atol=1e-12)


def test_compensation_path_uses_one_pooled_scale_for_all_segments() -> None:
    """A real compensation operation retains analytic fixed-scale path distances."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfying model result for any configured start."""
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
    """A degenerate pooled metric raises; the explicit Euclidean metric then orders the rows."""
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
