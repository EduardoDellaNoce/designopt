"""Check solver comparisons and numerical scaling against manual expectations.

Complete coordinate polls select the best qualifying value.
Incomplete polls retain budget status.
Literal Pareto fronts define ranks and crowding independently of the ranking implementation.
Finite coordinate and response unit changes preserve Gaussian-process predictions.
Parent selection retains weighted probabilities and distinct parents at extreme weight scales.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point.methods.bayesian_optimization import GaussianProcess
from designopt.point.methods.genetic_algorithm import (
    GeneticAlgorithmOptions,
    genetic_algorithm,
    roulette_wheel_selection,
)
from designopt.point.methods.pareto_search import (
    ParetoSearchOptions,
    _crowding_distance,
    _nondominated_ranks,
    nondominated_mask,
    pareto_search,
)
from designopt.point.methods.pattern_search import PatternSearchOptions, pattern_search
from designopt.point.problem import NonlinearConstraints, OptimizationProblem
from designopt.point.results import OptimizationStatus


@pytest.mark.parametrize("infeasible", [False, True])
def test_complete_poll_ranks_qualified_objectives_without_repeating_threshold(
    infeasible: bool,
) -> None:
    """The values 8 and 7.5 both improve 10 by more than one; select 7.5.

    Equal infeasible residuals preserve the same objective tie-break rule.
    """
    constraints = (
        NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1)))
        if infeasible
        else None
    )
    problem = OptimizationProblem.from_bounds(
        lambda points: 10.0 - 1.25 * points[:, 0] - 56.25 * points[:, 0] ** 2,
        [0.0],
        [-1.0],
        [1.0],
        constraints=constraints,
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(complete_poll=True, objective_tolerance=1.0, max_iterations=1),
    )
    np.testing.assert_allclose(result.point, [0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(7.5, abs=1e-12)
    accepted_values = result.history[0].poll_objectives[result.history[0].accepted]
    np.testing.assert_allclose(accepted_values, [7.5], atol=1e-12)


def test_complete_poll_keeps_feasibility_and_violation_priority() -> None:
    """Lower residual violation outranks a lower objective for infeasible candidates."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 10.0 - 1.25 * points[:, 0] - 56.25 * points[:, 0] ** 2,
        [0.0],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: 2.0 - np.abs(points[:, [0]]) + 0.5 * points[:, [0]]
        ),
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(complete_poll=True, objective_tolerance=1.0, max_iterations=1),
    )
    np.testing.assert_allclose(result.point, [-0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(8.0, abs=1e-12)
    np.testing.assert_allclose(result.final_constraints.inequality, [[1.7]], atol=1e-12)
    assert not result.success


@pytest.mark.parametrize("complete_poll", [False, True])
def test_budget_truncated_unsuccessful_poll_cannot_claim_mesh_convergence(
    complete_poll: bool,
) -> None:
    """An unexamined improving direction prevents convergence evidence at the row cap."""
    problem = OptimizationProblem.from_bounds(lambda points: -points[:, 0], [0.0], [-1.0], [1.0])
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            complete_poll=complete_poll, max_evaluations=2, mesh_tolerance=0.06
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.counts.objective == 2
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)


def test_complete_unsuccessful_poll_can_converge_at_the_exact_row_cap() -> None:
    """A complete unsuccessful poll supplies mesh evidence even when it exhausts the budget."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [0.0], [-1.0], [1.0]
    )
    result = pattern_search(
        problem, options=PatternSearchOptions(max_evaluations=3, mesh_tolerance=0.06)
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert result.counts.objective == 3
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)


def test_callback_stop_precedes_truncated_poll_budget_status() -> None:
    """A callback can explicitly stop after an incomplete unsuccessful poll."""
    problem = OptimizationProblem.from_bounds(lambda points: -points[:, 0], [0.0], [-1.0], [1.0])
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            max_evaluations=2, mesh_tolerance=0.06, stop_callback=lambda record: True
        ),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert not result.success


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_capped_pareto_archive_preserves_resolved_spacing_across_objective_units(
    scale: float,
) -> None:
    """The wider interior gap at x=0.2 has crowding 1.8; x=0.1 has crowding 0.4."""
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * np.column_stack((points[:, 0], 1.0 - points[:, 0])),
        [[0.0], [0.1], [0.2], [1.0]],
        [0.0],
        [1.0],
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=4, max_iterations=0, archive_size_limit=3, front_tolerance=0.0
        ),
    )
    np.testing.assert_allclose(np.sort(result.pareto_designs[:, 0]), [0.0, 0.2, 1.0], atol=1e-12)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e308])
def test_crowding_normalizes_finite_extrema_without_span_overflow(scale: float) -> None:
    """Opposite objective extrema retain literal normalized interior gaps at any scale."""
    values = scale * np.array([[-1.0, 1.0], [-0.8, 0.8], [-0.6, 0.6], [1.0, -1.0]])
    distance = _crowding_distance(values)
    assert np.all(np.isinf(distance[[0, 3]]))
    np.testing.assert_allclose(distance[[1, 2]], [0.4, 1.8], atol=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e308])
def test_roulette_preserves_weight_ratios_and_distinct_parents(scale: float) -> None:
    """Weights in ratio 2:2:1 give first-parent probability 0.4 and distinct second parents."""
    pairs = roulette_wheel_selection(
        scale * np.array([1.0, 1.0, 0.5]), np.random.default_rng(42), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert np.all((pairs >= 0) & (pairs <= 2))
    assert np.mean(pairs[:, 0] == 0) == pytest.approx(0.4, abs=0.03)


def test_roulette_large_single_positive_weight_keeps_uniform_other_parent_fallback() -> None:
    """One positive weight selects the first parent and permits distinct zero-weight partners."""
    pairs = roulette_wheel_selection(
        np.array([1e308, 0.0, 0.0]), np.random.default_rng(21), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] == 0)
    assert set(pairs[:, 1]) <= {1, 2}
    assert np.mean(pairs[:, 1] == 1) == pytest.approx(0.5, abs=0.03)


def test_genetic_algorithm_accepts_large_injected_fitness_weights() -> None:
    """An injected fitness conversion can supply valid weights outside the default unit range."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [[0.0], [0.25], [0.5], [1.0]], [0.0], [1.0]
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            population_size=4, max_iterations=1, generator=np.random.default_rng(10)
        ),
        fitness_function=lambda values: np.full(values.shape, 1e308),
    )
    assert np.all(np.isfinite(result.final_population))
    assert np.all(problem.bounds.contains(result.final_population))
    assert np.isfinite(result.objective_value)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_gaussian_process_equivalent_coordinate_units_preserve_predictions(scale: float) -> None:
    """A dimensionless separation of one gives the same two-point posterior in every unit system."""
    points = scale * np.array([[0.0], [1.0]])
    model = GaussianProcess(points, np.array([0.0, 1.0]), length_scale=scale, noise=0.1)
    prediction = model.predict(points)
    np.testing.assert_allclose(
        prediction.mean, [0.1013234175215082, 0.8986765824784918], atol=1e-12
    )
    correlation = np.exp(-0.5)
    determinant = 1.21 - correlation**2
    latent_variance = 1.0 - (1.1 * (1.0 + correlation**2) - 2.0 * correlation**2) / determinant
    np.testing.assert_allclose(prediction.standard_deviation**2, latent_variance + 0.1, atol=1e-12)
    expected_likelihood = (
        -0.25 / (1.1 - correlation) - 0.5 * np.log(determinant) - np.log(2.0 * np.pi)
    )
    assert model.log_marginal_likelihood() == pytest.approx(expected_likelihood, abs=1e-12)


@pytest.mark.parametrize("length_scale", [1e-308, 1e308])
def test_gaussian_process_handles_overflowing_coordinate_differences(length_scale: float) -> None:
    """Opposite finite extrema have finite predictions even if their raw difference overflows."""
    points = np.array([[-1e308], [1e308]])
    model = GaussianProcess(points, np.array([0.0, 1.0]), length_scale=length_scale, noise=0.1)
    correlation = 0.0 if length_scale < 1.0 else np.exp(-2.0)
    decrease = 0.5 * (1.0 - correlation) / (1.1 - correlation)
    np.testing.assert_allclose(
        model.predict(points).mean, [0.5 - decrease, 0.5 + decrease], atol=1e-12
    )


def test_gaussian_process_constant_large_response_has_finite_mean_and_likelihood() -> None:
    """Constant 1e308 observations center to zero and predict their literal empirical mean."""
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([1e308, 1e308]), noise=0.1)
    prediction = model.predict([[0.0], [0.5], [2.0]])
    np.testing.assert_allclose(prediction.mean, [1e308] * 3, rtol=1e-14, atol=0.0)
    assert np.all(np.isfinite(prediction.standard_deviation))
    expected_likelihood = -0.5 * np.log(1.21 - np.exp(-1.0)) - np.log(2.0 * np.pi)
    assert model.log_marginal_likelihood() == pytest.approx(expected_likelihood, abs=1e-12)
    fitted = GaussianProcess.fit([[0.0], [1.0]], [1e308, 1e308], noise=0.1, max_iterations=2)
    np.testing.assert_allclose(fitted.predict([[0.5]]).mean, [1e308], rtol=1e-14, atol=0.0)


def test_gaussian_process_rejects_unrepresentable_centered_targets_at_construction() -> None:
    """Unrepresentable centered observations receive an actionable numerical range error."""
    with pytest.raises(ValueError, match=r"training_values.*numerical range"):
        GaussianProcess(np.array([[0.0], [1.0], [2.0]]), np.array([-1.7e308, 1.7e308, 1.7e308]))


def test_gaussian_process_rejects_unrepresentable_fitted_weights_at_construction() -> None:
    """Duplicate designs with opposite 1e308 responses require weights beyond the finite range.

    Observation noise 0.1 makes the covariance invertible. The centered difference
    mode has weights of magnitude 1e309, which float64 cannot represent.
    """
    with pytest.raises(ValueError, match=r"training_values.*fitted weights"):
        GaussianProcess(np.array([[0.0], [0.0]]), np.array([-1e308, 1e308]), noise=0.1)


@pytest.mark.parametrize(
    "objectives,tolerance,expected",
    [
        ([[3, 3], [0, 0], [2, 2], [1, 1]], 0.0, [3, 0, 2, 1]),
        ([[0, 0], [0, 0], [1, 1], [2, 2]], 0.0, [0, 0, 1, 2]),
        ([[0, 2], [1, 1], [2, 0], [2, 2], [3, 3]], 0.0, [0, 0, 0, 1, 2]),
        ([[0, 0], [0.5, 0.5], [1, 1], [1.5, 1.5]], 0.75, [0, 0, 1, 1]),
        ([[0, 0], [0.75, 0.75], [0.7501, 0.7501]], 0.75, [0, 0, 1]),
        ([[0, 0, 0], [-2e-6, 1e-6, 1e-6], [-1e-6, -1e-6, 2e-6]], 1e-6, [0, 0, 0]),
    ],
)
def test_pareto_ranks_match_literal_fronts_and_preserve_row_permutations(
    objectives: list[list[float]], tolerance: float, expected: list[int]
) -> None:
    """Strict tolerance, exact weak dominance, and duplicates determine these literal fronts."""
    values = np.array(objectives, dtype=np.float64)
    expected_ranks = np.array(expected)
    np.testing.assert_array_equal(_nondominated_ranks(values, tolerance), expected_ranks)
    np.testing.assert_array_equal(
        nondominated_mask(values, tolerance=tolerance), expected_ranks == 0
    )
    permutation = np.random.default_rng(4).permutation(values.shape[0])
    np.testing.assert_array_equal(
        _nondominated_ranks(values[permutation], tolerance), expected_ranks[permutation]
    )
