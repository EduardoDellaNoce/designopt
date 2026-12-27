# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stochastic parent selection and independent preservation of the best feasible observation."""

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods.stochastic_ranking_evolution_strategy import (
    StochasticRankingEvolutionStrategyIteration,
    StochasticRankingEvolutionStrategyOptions,
    stochastic_ranking_evolution_strategy,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("cap", [None, 1, 2])
def test_fixed_box_is_one_observation_without_a_convergence_claim(cap: int | None) -> None:
    """A sole observation stops on the cap only when it consumes every permitted row."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1.0], [1.0], [1.0])
    options = StochasticRankingEvolutionStrategyOptions(population_size=3, max_evaluations=cap)
    result = stochastic_ranking_evolution_strategy(problem, options=options)
    expected = (
        OptimizationStatus.MAX_EVALUATIONS if cap == 1 else OptimizationStatus.EVALUATIONS_COMPLETED
    )
    assert result.status is expected
    assert result.counts.objective == 1 and not result.success
    assert result.budget_exhausted == (cap == 1)


# Runarsson and Yao (2000), doi:10.1109/4235.873238, appendix and Table II.
def test_isres_approaches_the_intersection_of_the_g06_circles() -> None:
    """ISRES must find the narrow feasible region without claiming a certificate."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 10) ** 3 + (x[:, 1] - 20) ** 3,
        [50, 50],
        [13, 0],
        [100, 100],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.column_stack(
                (
                    100 - (x[:, 0] - 5) ** 2 - (x[:, 1] - 5) ** 2,
                    (x[:, 0] - 6) ** 2 + (x[:, 1] - 5) ** 2 - 82.81,
                )
            ),
            tolerance=0.0,
        ),
    )
    options = StochasticRankingEvolutionStrategyOptions(
        population_size=112, max_iterations=250, rng=7
    )
    result = stochastic_ranking_evolution_strategy(problem, options=options)
    assert result.feasible and result.objective_value == pytest.approx(-6961.81388, abs=0.1)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success


def test_sres_reaches_the_g11_equality_band() -> None:
    """SRES must balance objective and equality violation along the feasible parabola."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2 + (x[:, 1] - 1) ** 2,
        [-0.5, -0.5],
        [-1, -1],
        [1, 1],
        constraints=NonlinearConstraints(
            equality=lambda x: x[:, 1] - x[:, 0] ** 2,
            tolerance=1e-4,
        ),
    )
    options = StochasticRankingEvolutionStrategyOptions(
        variant="sres", population_size=80, max_iterations=100, rng=7
    )
    result = stochastic_ranking_evolution_strategy(problem, options=options)
    # Table II reports the best objective to three decimal places.
    assert result.feasible and result.objective_value == pytest.approx(0.750, abs=0.0005)


@pytest.mark.parametrize(("probability", "first"), [(0.0, 2), (1.0, 0)])
def test_probability_changes_parents_and_their_differential_steps(
    probability: float, first: int
) -> None:
    """Only the best mu minus one parents receive differential trials in rank order."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [[0, 1], [1, 1], [2, 1], [3, 1], [4, 1]],
        [-10, 1],
        [10, 1],
        constraints=NonlinearConstraints(inequality=lambda x: 2 - x[:, 0]),
    )
    options = StochasticRankingEvolutionStrategyOptions(
        population_size=5,
        parent_count=3,
        objective_probability=probability,
        max_iterations=1,
        rng=3,
    )
    result = stochastic_ranking_evolution_strategy(problem, options=options)
    assert result.initial_objective_value == 2.0
    generation = result.history[0]
    assert isinstance(generation, StochasticRankingEvolutionStrategyIteration)
    np.testing.assert_array_equal(generation.selected_indices, np.arange(first, first + 3))
    np.testing.assert_allclose(generation.population[:2, 0], [first - 0.85, first + 1 - 1.7])
    np.testing.assert_array_equal(generation.population[:, 1], 1)
    assert np.all(problem.bounds.contains(generation.population))
    assert result.history == stochastic_ranking_evolution_strategy(problem, options=options).history


def test_budget_preserves_the_constraint_witness_of_the_accepted_observation() -> None:
    """A later infeasible copy of a design must not replace its earlier feasible witness."""
    batches: list[int] = []

    def inequality(x: FloatArray) -> FloatArray:
        batches.append(len(x))
        return np.full(len(x), len(batches) - 1.0)

    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [[0.5]] * 4,
        [0],
        [1],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=16),
    )
    options = StochasticRankingEvolutionStrategyOptions(
        population_size=4, max_evaluations=0, retain_evaluations=True, rng=7
    )
    denied = stochastic_ranking_evolution_strategy(problem, options=options)
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and denied.feasible is None
    assert denied.counts.objective == denied.counts.constraints == 0
    assert denied.final_constraints is None and np.isnan(denied.objective_value)
    result = stochastic_ranking_evolution_strategy(
        problem, options=replace(options, max_evaluations=20)
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert batches == [4, 4] and result.counts.objective == result.counts.constraints == 8
    assert result.n_iterations == 1 and result.feasible
    assert result.final_constraints is not None and result.final_constraints.inequality[0, 0] == 0
    assert result.final_evaluation is not None and result.final_evaluation.objective == 0.5


def test_callback_sees_each_generation_despite_history_thinning() -> None:
    """A callback can stop on a generation outside the history stride."""
    seen: list[int] = []

    def stop(iteration: IterationRecord) -> bool:
        seen.append(iteration.iteration)
        return iteration.iteration == 3

    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1], [-1], [1])
    options = StochasticRankingEvolutionStrategyOptions(
        population_size=5, stop_callback=stop, history_stride=4, history_limit=1, rng=3
    )
    result = stochastic_ranking_evolution_strategy(problem, options=options)
    assert seen == [1, 2, 3] and result.status is OptimizationStatus.STOPPED
    assert [record.iteration for record in result.history] == [3]


def test_ranking_options_reject_invalid_probabilities_and_selection_sizes() -> None:
    """Invalid comparisons or a parent pool as large as the population must fail early."""
    with pytest.raises(ValueError, match="objective_probability"):
        StochasticRankingEvolutionStrategyOptions(objective_probability=np.nan)
    with pytest.raises(ValueError, match="parent_count"):
        StochasticRankingEvolutionStrategyOptions(parent_count=4, population_size=4)
