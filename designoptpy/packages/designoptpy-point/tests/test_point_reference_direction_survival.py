# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reference-direction survival in Pareto search."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    ParetoSearchOptions,
    pareto_search,
    reference_directions,
)
from designoptpy.point.methods.pareto_search import _associate_directions, _select_niches
from designoptpy.point.problem import EvaluationBudget


def test_perpendicular_distance_to_lines_ignores_direction_lengths() -> None:
    """Association uses distance to each line and keeps a small perpendicular offset."""
    directions = np.array([[0, 1e-250], [1e250, 1e250], [1, 0]])
    rows = np.array([[1, 4], [3, 2], [4, 1e-14], [0, 0]])
    indices, distances = _associate_directions(rows, directions)
    assert_array_equal(indices, [0, 1, 2, 0])
    assert_allclose(distances, [1, 1 / np.sqrt(2), 1e-14, 0], atol=0)


def test_empty_niche_compares_small_offsets_beside_a_large_coordinate() -> None:
    """Scaling the axial coordinate must not erase the perpendicular distances."""
    rows = np.array([[1e-200, 1e200, 3e-200], [2e-200, 1e200, 1e-200]])
    niches, distances = _associate_directions(rows, np.array([[0.0, 1.0, 0.0]]))
    assert_allclose(distances, np.sqrt([10.0, 5.0]) * 1e-200, atol=0)
    assert_array_equal(_select_niches(niches, distances, 0, 1, np.random.default_rng(7)), [1])


def test_distance_survives_when_each_projection_residual_rounds_to_zero() -> None:
    """Four half-unit offsets have a representable norm of one subnormal unit."""
    unit = np.nextafter(0.0, 1.0)
    rows = np.array([[1.0, unit, unit, 0.0, 0.0]])
    lines = np.array([[2.0, unit, unit, unit, unit]])
    _, distances = _associate_directions(rows, lines)
    assert_array_equal(distances, [unit])


def test_distance_just_above_half_a_subnormal_unit_rounds_up() -> None:
    """The stored square root of three is slightly below its exact value."""
    unit = np.nextafter(0.0, 1.0)
    rows = np.array([[unit, 0.0, 0.0]])
    a = np.sqrt(3.0)
    lines = np.array([[a, 1.0, 0.0], [0.0, unit, 1.0]])
    indices, distances = _associate_directions(rows, lines)
    assert_array_equal(indices, [0])
    assert_array_equal(distances, [unit])
    lines[0, 0] = np.nextafter(a, np.inf)
    with pytest.raises(ValueError, match="too small"):
        _associate_directions(rows, lines)


def test_niching_exhausts_candidates_and_balances_remaining_lines() -> None:
    """A full niche waits for empty ones, then admits any remaining member."""
    niches = np.array([0, 0, 1, 1, 2, 1, 0])
    distances = np.array([0.3, 0.1, 0.4, 0.2, 0.5, 0.7, 0.3])
    for seed in range(5):
        chosen = _select_niches(niches, distances, 2, 5, np.random.default_rng(seed))
        assert_array_equal(chosen[:2], [0, 1])
        assert set(chosen[2:4]) == {3, 4}
        assert chosen[4] in (2, 5)


def test_split_front_uses_normalized_distance_and_preserves_complete_front() -> None:
    """A constant column forces nadir scaling before the empty diagonal niche is filled."""
    # In normalized units, the first two rows occupy the axes. The next three
    # form the split front. The final row belongs to a worse front.
    normalized = np.array(
        [[1, 0, 0], [0, 1, 0], [1, 0.75, 0], [1.01, 0.5, 0], [0.1, 1.1, 0], [100, 100, 0]]
    )
    values = normalized * [0.25, 3, 1] + [12, -42, 7]
    batches = iter((values[:3], values[3:]))
    problem = OptimizationProblem.from_bounds(lambda x: next(batches), [[0.0]], [0.0], [1.0])
    directions = np.array([[1.0, 0, 0], [0, 1, 0], [1, 1, 0]])
    options = ParetoSearchOptions(
        population_size=3,
        survival="reference-directions",
        reference_directions=directions,
        rng=7,
        stop_callback=lambda record: record.niche_selection_count == 1,
    )
    directions[:] = 0
    result = pareto_search(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.counts.objective == 6
    assert_array_equal(result.final_population_objectives, values[:3])
    assert_array_equal(result.pareto_objectives, values[:2])
    record = result.history[0]
    assert record.niche_indices is not None and not record.niche_indices.flags.writeable
    assert_array_equal(record.niche_indices, [0, 1, 2])
    assert record.niche_distances is not None
    assert_allclose(record.niche_distances, [0, 0, 0.25 / np.sqrt(2)])


def test_default_lattice_preserves_coverage_and_seeded_replay_at_budget() -> None:
    """Four directions keep the four axes while a denied batch leaves the record intact."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x,
        np.eye(4),
        np.zeros(4),
        np.ones(4),
        evaluation_budget=EvaluationBudget(total=8),
    )
    options = ParetoSearchOptions(
        population_size=4, survival="reference-directions", crossover_rate=0, mutation_rate=0, rng=3
    )
    result = pareto_search(problem, options=options)
    explicit = replace(options, reference_directions=reference_directions(4, 1))
    replay = pareto_search(problem, options=explicit)
    assert result.history == replay.history
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 8
    assert len(result.history) == 1
    record = result.history[0]
    assert record.niche_selection_count == 4
    assert record.niche_indices is not None
    assert_array_equal(np.sort(record.niche_indices), np.arange(4))
    assert_array_equal(record.population, reference_directions(4, 1)[record.niche_indices])


def test_infeasible_split_never_reads_skipped_objectives() -> None:
    """An infeasible tie keeps violation ordering and requires no objective columns."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x,
        [[0.0], [0.5], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: np.ones_like(x)),
    )
    options = ParetoSearchOptions(
        population_size=3,
        max_iterations=2,
        survival="reference-directions",
        skip_infeasible_objectives=True,
        rng=9,
    )
    result = pareto_search(problem, options=options)
    assert result.counts.objective == 0
    assert_array_equal(result.final_population, problem.initial_design)
    for record in result.history:
        assert record.niche_indices is None and record.niche_distances is None
        assert record.niche_selection_count == 0


def test_reference_directions_require_distinct_nonnegative_lines_of_the_right_width() -> None:
    """Invalid line geometry and directions supplied for crowding fail before selection."""
    with pytest.raises(ValueError, match="reference_directions"):
        ParetoSearchOptions(reference_directions=np.eye(2))
    options = ParetoSearchOptions(survival="reference-directions")
    for invalid in ([[0, 0]], [[-1, 1]], [[0, np.inf]], [[1, 1], [2, 2]]):
        with pytest.raises(ValueError, match="reference_directions"):
            replace(options, reference_directions=np.array(invalid))

    def objective(x: FloatArray) -> FloatArray:
        """Return two conflicting objectives."""
        return np.hstack((x, 1 - x))

    problem = OptimizationProblem.from_bounds(objective, [[0.0]], [0.0], [1.0])
    with pytest.raises(ValueError, match="reference_directions"):
        pareto_search(problem, options=replace(options, reference_directions=np.eye(3)))
