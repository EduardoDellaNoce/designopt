# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalar comparisons, neighborhood updates and evidence in decomposition evolution."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from designoptpy.point.benchmarks import pareto_reference_front, zdt
from designoptpy.point.methods.decomposition_evolution import (
    DecompositionEvolutionIteration,
    DecompositionEvolutionOptions,
    decomposition_evolution,
)
from designoptpy.point.methods.multiobjective import nondominated_mask
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


@pytest.mark.parametrize(
    ("scalarization", "improved"),
    [
        ("tchebycheff", [0]),
        ("weighted-sum", [0, 3]),
        ("penalty-boundary-intersection", [0, 2]),
    ],
)
def test_updated_ideal_and_neighbor_weights_decide_replacements(
    scalarization: Literal["tchebycheff", "weighted-sum", "penalty-boundary-intersection"],
    improved: list[int],
) -> None:
    """A new ideal changes the first incumbent score before the replacement comparison."""
    initial = np.array([[3, 0], [9, 9], [2, 0], [2, 1.8]])
    child = np.array([[0.0, 2.0]])
    # The ideal moves from (2, 0) to (0, 0). The first Tchebycheff score
    # increases from 0.5 to 1.5. The child scores 1. Slot 1 is outside the neighborhood.
    observations = iter((initial, child))
    problem = OptimizationProblem.from_bounds(
        lambda points: next(observations),
        [[0.0], [0.2], [0.6], [1.0]],
        [0.0],
        [1.0],
    )
    options = DecompositionEvolutionOptions(
        weights=np.array([[1, 1], [0, 1], [2, 3], [9, 11]]),
        neighborhood_size=3,
        neighborhood_probability=0,
        scalarization=scalarization,
        max_evaluations=5,
        rng=8,
    )
    result = decomposition_evolution(problem, options=options)
    expected = initial.copy()
    expected[improved] = child
    np.testing.assert_array_equal(result.final_population_objectives, expected)
    np.testing.assert_array_equal(result.pareto_objectives, [[2.0, 0.0], [0.0, 2.0]])
    assert result.n_iterations == 0 and not result.history
    assert result.counts.objective == 5 and result.counts.objective_batches == 2
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success


def test_differential_variation_uses_current_neighbors_and_retains_the_zdt1_front() -> None:
    """Differential parents use earlier replacements and the archive keeps rejected children."""
    initial = np.column_stack((np.arange(5, 11) / 16, np.zeros(6)))
    problem = OptimizationProblem.from_bounds(zdt, initial, [0.0, 0.0], [1.0, 0.0])
    options = DecompositionEvolutionOptions(
        population_size=6,
        neighborhood_size=3,
        neighborhood_probability=1.0,
        variation="differential",
        differential_weight=0.25,
        mutation_rate=0,
        max_replacements=1,
        stop_callback=lambda record: record.iteration == 1,
        rng=3,
    )
    result = decomposition_evolution(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.counts.objective == 12 and result.counts.subproblems == 6
    (record,) = result.history
    assert isinstance(record, DecompositionEvolutionIteration)
    assert not record.weights.flags.writeable
    current = initial.copy()
    for slot, (first, second) in enumerate(record.parents):
        start = max(0, min(slot - 1, 3))
        neighborhood = set(range(start, start + 3))
        assert {slot, first, second} == neighborhood
        expected = current[slot] + 0.25 * (current[first] - current[second])
        np.testing.assert_allclose(record.offspring[slot], expected)
        (replaced,) = record.replacements[slot]
        if replaced != -1:
            assert replaced in neighborhood
            current[replaced] = expected
    np.testing.assert_allclose(result.final_population, current)
    archive = result.pareto_objectives
    np.testing.assert_allclose(archive, pareto_reference_front("ZDT1", archive[:, :1]))
    assert nondominated_mask(archive).all()
    np.testing.assert_array_equal(
        np.unique(result.pareto_designs, axis=0),
        np.unique(np.vstack((initial, record.offspring)), axis=0),
    )
    repeated = decomposition_evolution(problem, options=options)
    np.testing.assert_array_equal(repeated.final_population, result.final_population)


def test_constraint_observations_survive_replacement_and_denied_archive_check() -> None:
    """A denied final check preserves the accepted constraints and the loop status."""
    residuals = iter((np.array([3.0, 4.0]), np.array([0.1]), np.array([1.0])))
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], -x[:, 0])),
        [[0.0], [4.0]],
        [0.0],
        [4.0],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: next(residuals), tolerance=0.2),
        evaluation_budget=EvaluationBudget(total=8),
    )
    options = DecompositionEvolutionOptions(
        population_size=2,
        max_iterations=1,
        max_evaluations=10,
        rng=3,
    )
    denied = decomposition_evolution(problem, options=replace(options, max_evaluations=0))
    assert denied.counts.objective == denied.counts.constraints == 0
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS
    assert denied.feasible is None and denied.final_population_constraints is None
    result = decomposition_evolution(problem, options=options)
    assert result.counts.objective == result.counts.constraints == 4
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert result.feasible is None and not result.success
    assert result.final_population_constraints is not None
    np.testing.assert_array_equal(result.final_population_constraints.inequality, [[0.1], [0.1]])
    assert problem.domain_contains(result.final_population).all()
    assert result.pareto_designs.shape == (1, 1)
    record = result.history[0]
    assert isinstance(record, DecompositionEvolutionIteration)
    np.testing.assert_array_equal(record.ideal_point, result.pareto_objectives[0])


def test_invalid_weight_and_neighborhood_combinations_raise() -> None:
    """Repeated directions and too few independent parents cannot define subproblems."""
    with pytest.raises(ValueError, match="weights"):
        DecompositionEvolutionOptions(weights=np.array([[1, 2], [3, 6]]))
    with pytest.raises(ValueError, match="neighborhood_size"):
        DecompositionEvolutionOptions(variation="differential", neighborhood_size=2)
    with pytest.raises(ValueError, match="max_replacements"):
        DecompositionEvolutionOptions(neighborhood_size=3, max_replacements=4)
    with pytest.raises(ValueError, match="boundary_penalty"):
        DecompositionEvolutionOptions(boundary_penalty=1.0)
