# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalar and hypervolume acquisitions against independent gain calculations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import pareto_reference_front, zdt
from designoptpy.point.methods.bayesian_optimization import expected_improvement
from designoptpy.point.methods.multiobjective import pareto_hypervolume
from designoptpy.point.methods.multiobjective_bayesian_optimization import (
    MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions,
    _exact_ehvi,
    _parego_scores,
    _sampled_ehvi,
    multiobjective_bayesian_optimization,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def test_parego_preserves_the_middle_tradeoff_under_translation_and_scaling() -> None:
    """Normalizing three adjacent floats must keep their midpoint at one half."""
    low = 1582063575463.5703
    step = np.spacing(low)
    weights = np.array([0.63, 0.37])
    maximum = np.finfo(float).max
    for column in ([0, 0.5, 1], [low, low + step, low + 2 * step], [-maximum, 0, maximum]):
        values = np.column_stack((column, [1.0, 0.1, 0.0]))
        scores = _parego_scores(values, weights, 0.05)
        assert_allclose(scores, [0.3885, 0.3326, 0.6615])


def test_sampled_volume_preserves_thin_boxes_in_every_axis_order() -> None:
    """Intermediate areas can underflow or overflow even when the box volume fits."""
    zeros = np.zeros((1, 3))
    for direction in (1, -1):
        widths = np.exp2(direction * np.array([-600, -600, 500]))
        for axis in range(3):
            scores = _sampled_ehvi(
                zeros, zeros, np.empty((0, 3)), np.roll(widths, axis), 4, np.random.default_rng(1)
            )
            assert_array_equal(scores, [2.0 ** (-700 * direction)])


def test_sampled_volume_keeps_small_deviations_on_translated_axes() -> None:
    """A common offset cannot turn a random prediction into a point mass."""
    front = np.empty((0, 3))
    deviation = np.full((1, 3), 0.01)

    def gain(offset: float) -> FloatArray:
        reference = np.full(3, offset)
        return _sampled_ehvi(
            reference[None, :], deviation, front, reference, 1024, np.random.default_rng(1)
        )

    assert gain(0.0)[0] > 0
    assert_allclose(gain(1e15), gain(0.0), atol=0)


def test_distant_trial_cannot_suppress_a_unit_box() -> None:
    """Trial volumes must not underflow in the units of unrelated candidates."""
    means = np.array([[0.0] * 3, [2.0**600] * 3])
    scores = _sampled_ehvi(
        means, np.zeros_like(means), np.empty((0, 3)), np.ones(3), 4, np.random.default_rng(1)
    )
    assert_array_equal(scores, [1.0, 0.0])


def test_each_trial_uses_its_own_volume_units() -> None:
    """A distant deterministic trial must not erase a deviation in another row."""
    means = np.array([[0.0] * 3, [2.0**600] * 3])
    deviations = np.array([[1e-200, 1e100, 1e100], [0.0] * 3])

    def sample(count: int) -> FloatArray:
        return _sampled_ehvi(
            means[:count],
            deviations[:count],
            np.empty((0, 3)),
            np.zeros(3),
            1024,
            np.random.default_rng(1),
        )

    assert sample(1)[0] > 0
    assert_allclose(sample(2), [sample(1)[0], 0.0], rtol=1e-14, atol=0)
    planar = np.array([[1e-200, 1e200], [0.0, 0.0]])
    gains = _exact_ehvi(means[:, :2], planar, np.empty((0, 2)), np.zeros(2))
    assert_allclose(gains, [1 / (2 * np.pi), 0.0])


def test_sampled_volume_distinguishes_underflow_from_no_improvement() -> None:
    """A positive volume below the numeric range cannot decide a tie among zero scores."""
    reference = np.full(3, 2.0**-400)
    means = np.array([[0.0] * 3, [-1.0] * 3])
    front = np.empty((0, 3))
    rng = np.random.default_rng(1)
    with pytest.raises(FloatingPointError, match="positive sampled gains"):
        _sampled_ehvi(means[:1], np.zeros((1, 3)), front, reference, 512, rng)
    scores = _sampled_ehvi(means, np.zeros_like(means), front, reference, 512, rng)
    assert_array_equal(scores, [0.0, 1.0])


def test_small_deterministic_volume_survives_averaging_across_blocks() -> None:
    """Averaging several identical blocks must preserve a representable subnormal volume."""
    means = np.zeros((1, 3))
    widths = np.exp2([-500.0, -500.0, -73.0])
    for count in (128, 512, 1024):
        scores = _sampled_ehvi(
            means, means, np.empty((0, 3)), widths, count, np.random.default_rng(1)
        )
        assert_array_equal(scores, [2.0**-1073])


def test_planar_gain_keeps_a_rare_improvement_on_a_long_strip() -> None:
    """The normal tail can underflow even though the expected area is representable."""
    means = np.array([[38.0, 0.0], [40.0, 0.0]])
    deviations = np.array([[1.0, 1e300]] * 2)
    gains = _exact_ehvi(means, deviations, np.empty((0, 2)), np.zeros(2))
    # High-precision integration of each normal tail times 1e300 / sqrt(2 pi).
    assert_allclose(gains, [3.025080300614363e-18, 3.641682660049285e-52], rtol=1e-10, atol=0)


def test_planar_ehvi_preserves_a_finite_area_across_an_overflowing_width() -> None:
    """The first axis spans two to the power 1024 while the area is four."""
    means = np.array([[-(2.0**1023), 0.0]])
    reference = np.array([2.0**1023, 2.0**-1022])
    gains = _exact_ehvi(means, np.zeros_like(means), np.empty((0, 2)), reference)
    assert_array_equal(gains, [4.0])


def test_negligible_gaussian_tail_does_not_hide_a_representable_gain() -> None:
    """A trial thirty deviations beyond the reference cannot invalidate a better trial."""
    means = np.array([[0.0, 0.0], [30.0, 30.0]])
    gains = _exact_ehvi(means, np.ones_like(means), np.empty((0, 2)), np.zeros(2))
    assert_allclose(gains, [1 / (2 * np.pi), 0.0])


def test_parego_rescores_all_observations_and_selects_expected_improvement() -> None:
    """Changing the weights must also change the training responses for earlier designs."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((100 * x, (1 - x) ** 2, np.ones_like(x))),
        [[0], [1]],
        [0],
        [1],
    )
    options = MultiobjectiveBayesianOptions(
        initial_evaluations=3, trial_batch_size=16, max_iterations=2, rng=3
    )
    result = multiobjective_bayesian_optimization(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.model_fits == result.counts.subproblems == 2
    assert result.acquisition_rows == sum(len(step.trial_points) for step in result.history)
    first, second = result.history
    assert first.weights is not None and second.weights is not None
    assert not np.array_equal(first.weights, second.weights)
    for step in result.history:
        (model,) = step.surrogates
        assert step.weights is not None
        assert_allclose(step.weights.sum(), 1)
        values = step.population_objectives[:-1]
        weighted = ((values - values.min(axis=0)) / [100, 1, 1]) * step.weights
        scores = weighted.max(axis=1) + 0.05 * weighted.sum(axis=1)
        assert_allclose(model.training_values, scores)
        assert_allclose(step.log_marginal_likelihoods, [model.log_marginal_likelihood()])
        gains = expected_improvement(step.trial_points, model, float(scores.min()))
        assert_allclose(step.predicted_improvement, gains)
        assert_array_equal(step.offspring[0], step.trial_points[gains.argmax()])


def test_planar_ehvi_matches_inclusion_exclusion_on_zdt1() -> None:
    """Subtract overlap with both endpoint boxes and add their intersection back once."""
    problem = OptimizationProblem.from_bounds(zdt, [[0, 0], [1, 0]], [0, 0], [1, 0])
    reference = np.array([1.5, 1.5])
    options = MultiobjectiveBayesianOptions(
        acquisition="ehvi",
        initial_evaluations=2,
        trial_batch_size=12,
        max_iterations=2,
        hypervolume_reference_point=reference,
        rng=8,
    )
    result = multiobjective_bayesian_optimization(problem, options=options)
    first = result.history[0]
    axis_gains = [
        [expected_improvement(first.trial_points, model, threshold) for threshold in (0, 1, 1.5)]
        for model in first.surrogates
    ]
    (x0, x1, xr), (y0, y1, yr) = axis_gains
    expected = xr * yr - (xr - x0) * (yr - y1) - (xr - x1) * (yr - y0) + (xr - x1) * (yr - y1)
    assert_allclose(first.predicted_improvement, expected, atol=1e-14)
    assert result.model_fits == 4
    assert result.counts.objective == len(result.pareto_designs) == 4
    for step in result.history:
        assert step.weights is None
        assert np.all(problem.domain_contains(step.population))
        assert_allclose(
            step.pareto_objectives, pareto_reference_front("ZDT1", step.pareto_designs[:, :1])
        )
        assert step.hypervolume == pareto_hypervolume(step.pareto_objectives, reference)
    assert result.final_hypervolume == result.history[-1].hypervolume


def test_sampled_ehvi_requires_opt_in_and_replays_beyond_retention() -> None:
    """Sampled acquisitions must keep exact archive volumes and full callback timing."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x, x**2, x + 1)), [[0.4], [0.8]], [0], [1]
    )
    options = MultiobjectiveBayesianOptions(
        acquisition="ehvi",
        initial_evaluations=2,
        trial_batch_size=3,
        fit_hyperparameters=False,
        history_limit=1,
        rng=3,
    )
    with pytest.raises(ValueError, match="monte_carlo_samples"):
        multiobjective_bayesian_optimization(problem, options=options)

    seen: list[MultiobjectiveBayesianIteration] = []

    def stop(step: MultiobjectiveBayesianIteration) -> bool:
        """Stop after the second completed observation."""
        seen.append(step)
        return step.iteration == 2

    sampled = replace(options, monte_carlo_samples=16384, stop_callback=stop)
    result = multiobjective_bayesian_optimization(problem, options=sampled)
    replay = multiobjective_bayesian_optimization(
        problem, options=replace(sampled, retain_surrogates=False)
    )
    assert result.status is OptimizationStatus.STOPPED and result.n_iterations == 2
    assert len(result.history) == 1 and len(seen) == 4
    assert result.model_fits == 6
    assert_array_equal(result.final_population, replay.final_population)
    reference = result.hypervolume_reference_point
    assert reference is not None
    # One initial row dominates the other. The expected gain is the expected
    # box volume minus its overlap with this single dominating box.
    first = seen[0]
    lower = first.population_objectives[0]
    total = np.ones(len(first.trial_points))
    overlap = total.copy()
    for model, low, high in zip(first.surrogates, lower, reference, strict=True):
        length = expected_improvement(first.trial_points, model, high)
        total *= length
        overlap *= length - expected_improvement(first.trial_points, model, low)
    exact = total - overlap
    assert_allclose(first.predicted_improvement, exact, atol=0.1 * exact.max())
    for step, repeated in zip(seen[:2], seen[2:], strict=True):
        assert not repeated.surrogates and repeated.log_marginal_likelihoods.shape == (3,)
        assert_array_equal(step.predicted_improvement, repeated.predicted_improvement)
        assert step.hypervolume == pareto_hypervolume(step.pareto_objectives, reference)


@pytest.mark.parametrize(("cap", "rows", "steps"), [(0, 0, 0), (3, 0, 0), (9, 5, 1)])
def test_evaluation_caps_charge_only_observed_rows(cap: int, rows: int, steps: int) -> None:
    """A denied initial batch or next observation cannot create a fitted step."""
    calls: list[int] = []

    def objectives(points: FloatArray) -> FloatArray:
        """Count every objective row."""
        calls.append(len(points))
        return np.column_stack((points, 1 - points))

    problem = OptimizationProblem.from_bounds(
        objectives, [0], [0], [1], evaluation_budget=EvaluationBudget(5)
    )
    options = MultiobjectiveBayesianOptions(initial_evaluations=4, max_evaluations=cap, rng=4)
    result = multiobjective_bayesian_optimization(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == sum(calls) == rows
    assert result.counts.objective_batches == len(calls)
    assert result.model_fits == result.n_iterations == steps
    assert result.problem is problem


def test_integer_search_keeps_only_feasible_observations_when_final_check_is_denied() -> None:
    """The first feasible row must survive a denied archive check without a verdict."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x, x**2)),
        [[0], [0]],
        [0],
        [1],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: 1 - x),
    )
    options = MultiobjectiveBayesianOptions(
        acquisition="ehvi", initial_evaluations=2, max_iterations=1, max_evaluations=4, rng=5
    )
    result = multiobjective_bayesian_optimization(problem, options=options)
    assert result.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.feasible is None and result.final_hypervolume is None
    assert result.counts.objective == result.counts.constraints == 2
    assert_array_equal(result.pareto_designs, [[1]])
    assert_array_equal(result.hypervolume_reference_point, [1, 1])
    assert result.final_population_constraints is not None
    assert_array_equal(result.final_population_constraints.inequality, [[1], [0]])


def test_no_new_trial_is_not_convergence() -> None:
    """Exhausting the integer box must not produce a repeated observation or success."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x, x)), [[0], [1]], [0], [1], integer_variables=[0]
    )
    options = MultiobjectiveBayesianOptions(initial_evaluations=2, rng=1)
    result = multiobjective_bayesian_optimization(problem, options=options)
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP and not result.success
    assert result.model_fits == result.n_iterations == 0
    assert result.counts.objective == 2
    assert_array_equal(result.pareto_designs, [[0]])


def test_invalid_acquisition_configuration_names_the_field() -> None:
    """Reject sampling that cannot affect the requested acquisition."""
    with pytest.raises(ValueError, match="monte_carlo_samples"):
        MultiobjectiveBayesianOptions(monte_carlo_samples=20)
    with pytest.raises(ValueError, match="augmentation"):
        MultiobjectiveBayesianOptions(augmentation=np.inf)
    problem = OptimizationProblem.from_bounds(lambda x: np.column_stack((x, x)), [0], [0], [1])
    options = MultiobjectiveBayesianOptions(acquisition="ehvi", monte_carlo_samples=20, rng=1)
    with pytest.raises(ValueError, match="monte_carlo_samples"):
        multiobjective_bayesian_optimization(problem, options=options)
