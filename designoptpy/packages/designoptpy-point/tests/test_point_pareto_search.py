# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check nondominated sorting, Pareto archives, hypervolume, and Pareto-search policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    FeasibleStartOptions,
    LinearConstraints,
    MultiobjectiveOptimizationResult,
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    solve,
)
from designoptpy.point.methods.multiobjective import (
    HypervolumeOptions,
    nondominated_mask,
    pareto_hypervolume,
)
from designoptpy.point.methods.pareto_search import _nondominated_ranks, pareto_search
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import OptimizationStatus


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a problem on [-2, 2] that starts at zero, with objective x**2 by default."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _pareto_options(seed: int) -> ParetoSearchOptions:
    """Return zero-iteration, four-member Pareto-search options with a seeded generator."""

    return ParetoSearchOptions(
        max_iterations=0,
        population_size=4,
        rng=default_rng(seed),
    )


def _two_objectives(points: FloatArray) -> FloatArray:
    """Return the conflicting objectives x**2 and (1 - x)**2."""

    return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))


def _solve_pareto(
    problem: OptimizationProblem,
    **policies: ParetoSearchOptions | FeasibleStartOptions | bool | str,
) -> MultiobjectiveOptimizationResult:
    """Run Pareto search through solve and assert a multiobjective result."""

    result = solve(problem, "pareto-search", **policies)  # type: ignore[arg-type]
    assert isinstance(result, MultiobjectiveOptimizationResult)
    return result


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
    """Dominance ranks match literal fronts with tolerance, duplicates, and row permutations."""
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


def test_near_equal_pareto_vectors_have_an_acyclic_front() -> None:
    """Tolerance comparisons of near-equal vectors create no cycle that empties the front."""
    values = 1e-6 * np.array([[0, 0, 0], [-2, 1, 1], [-1, -1, 2]])
    np.testing.assert_array_equal(nondominated_mask(values, tolerance=1e-6), [True, True, True])
    problem = OptimizationProblem(lambda points: points, values, Bounds([-1e-5] * 3, [1e-5] * 3))
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=3, max_iterations=1, rng=np.random.default_rng(42)
        ),
    )
    assert result.pareto_designs.shape[0] > 0
    assert np.all(np.isfinite(result.pareto_designs))
    assert np.all(problem.bounds.contains(result.pareto_designs))
    np.testing.assert_allclose(result.pareto_objectives, result.pareto_designs, atol=1e-12)
    np.testing.assert_array_equal(nondominated_mask([[0.0, 0.0], [1.0, 1.0]]), [True, False])


def _scaled_linear_tradeoff(scale: float) -> OptimizationProblem:
    """Return the objectives 2x - 1 and 1 - 2x times scale at x = 0, 0.1, 0.2, and 1."""
    return OptimizationProblem.from_bounds(
        lambda points: (
            scale * np.column_stack((2.0 * points[:, 0] - 1.0, 1.0 - 2.0 * points[:, 0]))
        ),
        [[0.0], [0.1], [0.2], [1.0]],
        [0.0],
        [1.0],
    )


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_capped_pareto_archive_preserves_resolved_spacing_across_objective_units(
    scale: float,
) -> None:
    """A three-member cap removes the most crowded member x = 0.1 at every objective scale."""
    result = pareto_search(
        _scaled_linear_tradeoff(scale),
        options=ParetoSearchOptions(
            population_size=4, max_iterations=0, archive_size_limit=3, front_tolerance=0.0
        ),
    )
    # Normalized neighbor gaps give crowding 0.4 at x = 0.1 and 1.8 at x = 0.2.
    np.testing.assert_allclose(np.sort(result.pareto_designs[:, 0]), [0.0, 0.2, 1.0], atol=1e-12)


def test_objective_span_above_float64_range_is_an_owned_error() -> None:
    """An objective span above the float64 range raises instead of corrupting crowding."""
    # At scale 1e308 the finite objectives span 2e308.
    with pytest.raises(ValueError, match="exceeds the float64 range"):
        pareto_search(
            _scaled_linear_tradeoff(1e308),
            options=ParetoSearchOptions(
                population_size=4, max_iterations=0, archive_size_limit=3, front_tolerance=0.0
            ),
        )


def test_pareto_search_returns_a_dedicated_nondominated_archive() -> None:
    """Pareto search keeps both front extremes and reports a budget stop, not convergence."""

    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
        np.array([[0.0], [1.0]]),
        np.array([0.0]),
        np.array([1.0]),
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            max_iterations=4,
            population_size=12,
            rng=default_rng(44),
        ),
    )
    # Four generations end at the iteration budget: the archive is usable, not converged.
    assert result.feasible and not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.pareto_designs.shape[1] == 1
    assert result.pareto_objectives.shape[1] == 2
    assert np.all(nondominated_mask(result.pareto_objectives))
    assert np.any(np.isclose(result.pareto_designs[:, 0], 0.0))
    assert np.any(np.isclose(result.pareto_designs[:, 0], 1.0))
    dispatched = solve(
        problem,
        "pareto-search",
        options=ParetoSearchOptions(
            max_iterations=1,
            population_size=6,
            rng=default_rng(45),
        ),
    )
    assert dispatched.pareto_objectives.shape[1] == 2


def test_pareto_history_cap_preserves_a_useful_feasible_archive() -> None:
    """A history cap changes neither the archive evidence nor the completed generation count."""
    front_tolerance = 1e-6
    problem = OptimizationProblem(
        lambda x: np.column_stack((x[:, 0] ** 2, (1.0 - x[:, 0]) ** 2)),
        # Adjacent values can have the same rounded second objective.
        # Their first objectives can differ. Archive rows remain valid when this improvement is
        # below tolerance.
        [[0.5], [0.1], [0.10000000000000002]],
        Bounds([0.0], [1.0]),
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=4,
            max_iterations=3,
            max_stall_iterations=20,
            history_limit=1,
            front_tolerance=front_tolerance,
            rng=np.random.default_rng(31),
        ),
    )
    assert result.feasible and not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 3
    assert len(result.history) <= 1
    assert result.history[-1].iteration == result.n_iterations
    assert result.pareto_designs.shape[0] > 0
    assert np.all(result.pareto_designs >= 0.0) and np.all(result.pareto_designs <= 1.0)
    coordinates = result.pareto_designs[:, 0]
    assert result.pareto_objectives.shape == (coordinates.size, 2)
    # On [0, 1], sqrt(f1)=x and sqrt(f2)=1-x identify the analytic Pareto front.
    # Improving either objective worsens the other.
    # Subtraction, squaring, and square roots at unit scale incur a few rounding units.
    # Tolerance 1e-12 allows this rounding and remains much smaller than the search margin.
    np.testing.assert_allclose(
        np.sqrt(result.pareto_objectives),
        np.column_stack((coordinates, 1.0 - coordinates)),
        rtol=0.0,
        atol=1e-12,
    )
    ordered_objectives = result.pareto_objectives[np.argsort(coordinates)]
    changes = np.diff(ordered_objectives, axis=0)
    assert np.all(changes[:, 0] >= -front_tolerance)
    assert np.all(changes[:, 1] <= front_tolerance)
    assert np.any(np.isclose(coordinates, 0.5, rtol=0.0, atol=1e-12))
    np.testing.assert_allclose(
        result.history[-1].pareto_designs, result.pareto_designs, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.history[-1].pareto_objectives, result.pareto_objectives, atol=1e-9
    )


def test_empty_pareto_archive_preserves_callback_stop() -> None:
    """An empty infeasible archive keeps the explicit callback stop status."""
    problem = _bounded_problem(
        lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1) ** 2)),
        NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=4,
            max_iterations=3,
            stop_callback=lambda iteration: True,
            rng=np.random.default_rng(2),
        ),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert not result.success
    assert not result.feasible


def _budgeted_pareto_problem(
    total: int, constraints: NonlinearConstraints | None = None
) -> OptimizationProblem:
    """Return the x**2 and (1 - x)**2 problem on [-2, 2] with a total callback-row budget."""
    return OptimizationProblem.from_bounds(
        _two_objectives,
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
        evaluation_budget=EvaluationBudget(total=total),
    )


def test_zero_budget_pareto_search_returns_the_initial_population_without_values() -> None:
    """A denied initial population gives MAX_EVALUATIONS, an empty archive, and no feasibility."""
    result = pareto_search(
        _budgeted_pareto_problem(0),
        options=ParetoSearchOptions(population_size=4, max_iterations=3, rng=7),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert result.feasible is None
    assert result.pareto_designs.shape == (0, 1)
    assert result.final_population.shape == (4, 1)
    assert_allclose(result.final_population[0], [0.0], atol=0.0)
    assert result.final_population_objectives.shape == (4, 0)
    assert result.final_population_constraints is None
    assert result.n_iterations == 0
    assert result.counts.objective == 0


def test_denied_offspring_batch_keeps_the_last_completed_archive() -> None:
    """A denied offspring batch keeps the last completed archive and the budget status."""
    result = pareto_search(
        # Four rows pay for the initial population only.
        _budgeted_pareto_problem(4),
        options=ParetoSearchOptions(population_size=4, max_iterations=3, rng=7),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.n_iterations == 0
    assert result.history == ()
    # Without constraints the final check needs no callback row.
    assert result.feasible is True
    assert result.final_population_objectives.shape == (4, 2)
    assert result.counts.objective == 4


def test_denied_final_archive_check_leaves_feasibility_unavailable() -> None:
    """A denied final archive check leaves feasibility unknown and keeps the loop status."""
    # Each batch costs four objective and four constraint rows. Sixteen rows pay for the
    # initial population and one generation, so the final archive check does not fit.
    problem = _budgeted_pareto_problem(
        16, NonlinearConstraints(inequality=lambda points: points[:, :1] - 10.0)
    )
    result = pareto_search(
        problem, options=ParetoSearchOptions(population_size=4, max_iterations=1, rng=7)
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert not result.qualification_available
    assert result.feasible is None
    assert not result.success and not result.converged
    assert result.pareto_designs.shape[0] > 0
    assert result.n_iterations == 1
    assert result.counts.constraints == 8


def test_final_pareto_check_removes_designs_rejected_by_changed_model() -> None:
    """A failed final check removes archive rows that a changed constraint model rejects."""
    valid = True

    def inequality(points: FloatArray) -> FloatArray:
        """Return -0.5 in the first call and 0.5 in every later call."""
        nonlocal valid
        residual = -0.5 if valid else 0.5
        valid = False
        return np.full((len(points), 1), residual)

    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0], 1.0 - points[:, 0])),
        [[0.0], [0.5], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    result = pareto_search(
        problem, options=ParetoSearchOptions(population_size=3, max_iterations=0)
    )
    assert result.pareto_designs.shape == (0, 1)
    assert result.pareto_objectives.shape == (0, 2)
    assert not result.feasible
    assert not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS


def test_pareto_result_reports_the_largest_archive_violation() -> None:
    """A Pareto result reports the largest raw constraint excess over its returned archive."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0], 1.0 - points[:, 0])),
        np.empty((0, 1)),
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: 0.6 - points[:, 0], tolerance=0.05
        ),
    )
    result = pareto_search(
        problem, options=ParetoSearchOptions(population_size=12, max_iterations=15, rng=3)
    )
    assert result.pareto_designs.shape[0] > 0
    expected = float(np.max(problem.evaluate_constraints(result.pareto_designs).violation(0.0)))
    assert result.constraint_violation == expected
    # Tolerance 0.05 keeps rows down to x = 0.55, so the raw excess can reach 0.05.
    assert 0.0 <= expected <= 0.05


def test_infeasible_initial_point_runs_and_retains_feasibility_phase() -> None:
    """Feasible-start recovery replaces an infeasible start and keeps its own result."""

    problem = OptimizationProblem.from_bounds(
        _two_objectives,
        np.array([0.1]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(
            inequality=lambda points: 0.75 - points[:, [0]],
        ),
    )
    result = _solve_pareto(
        problem,
        options=_pareto_options(11),
        log_evaluations=True,
        feasible_start=FeasibleStartOptions(),
    )

    assert result.feasibility_result is not None
    assert result.constraint_violation_feasible is not None
    assert float(result.constraint_violation_feasible) <= 1e-8
    assert result.initial_feasible_design[0, 0] >= (0.75 - 1e-6)
    assert result.constraint_log is not None


def test_disabled_feasibility_policy_preserves_all_initial_points() -> None:
    """Without feasible_start, Pareto search keeps every supplied initial point."""

    initial = np.array([[0.1], [0.8]])
    problem = OptimizationProblem.from_bounds(
        _two_objectives,
        initial,
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(
            inequality=lambda points: 0.75 - points[:, [0]],
        ),
    )
    result = _solve_pareto(problem, options=_pareto_options(12))

    assert_allclose(result.initial_feasible_design, initial)
    assert result.feasibility_result is None
    assert result.constraint_violation_feasible is None


def test_any_infeasible_initial_point_triggers_recovery() -> None:
    """An infeasible later seed triggers recovery even when the first seed is feasible."""

    problem = OptimizationProblem.from_bounds(
        _two_objectives,
        np.array([[0.8], [0.1]]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(
            inequality=lambda points: 0.75 - points[:, [0]],
        ),
    )
    result = _solve_pareto(
        problem, options=_pareto_options(13), feasible_start=FeasibleStartOptions()
    )

    assert result.feasibility_result is not None
    assert result.initial_feasible_design.shape == (1, 1)
    assert result.initial_feasible_design[0, 0] >= (0.75 - 1e-6)


def test_linear_constraints_participate_in_recovery() -> None:
    """Feasible-start recovery moves the start into the linear inequality -x <= -0.7."""

    problem = OptimizationProblem.from_bounds(
        _two_objectives,
        np.array([0.2]),
        np.array([0.0]),
        np.array([1.0]),
        linear_constraints=LinearConstraints(1, [[-1.0]], [-0.7]),
    )
    result = _solve_pareto(
        problem, options=_pareto_options(14), feasible_start=FeasibleStartOptions()
    )

    assert result.feasibility_result is not None
    assert result.initial_feasible_design[0, 0] >= (0.7 - 1e-6)


def test_policy_options_are_boolean() -> None:
    """Truthy nonboolean workflow policy values fail type validation."""

    problem = OptimizationProblem.from_bounds(
        _two_objectives,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
    )
    with pytest.raises(TypeError, match="log_evaluations"):
        _solve_pareto(problem, options=_pareto_options(15), log_evaluations=1)
    with pytest.raises(TypeError, match="feasible_start"):
        _solve_pareto(problem, options=_pareto_options(15), feasible_start=True)


def test_scalar_only_policies_reject_a_pareto_solver() -> None:
    """Scalar incumbent-selection and refinement policies reject the Pareto solver."""

    problem = OptimizationProblem.from_bounds(
        _two_objectives,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
    )
    with pytest.raises(ValueError, match="return_best_feasible"):
        _solve_pareto(problem, options=_pareto_options(16), return_best_feasible=True)
    with pytest.raises(ValueError, match="refinement"):
        _solve_pareto(problem, options=_pareto_options(16), refinement="scipy-minimize")


def test_hypervolume_equals_hand_computed_union_measures() -> None:
    """The hypervolume equals hand-computed union measures and a grid estimate."""
    # Boxes 3x1 and 2x3 below (4, 4) overlap in 2x1: 3 + 6 - 2 = 7.
    # A row on the reference boundary adds nothing.
    assert pareto_hypervolume([[1.0, 3.0], [2.0, 1.0]], [4.0, 4.0]) == 7.0
    assert pareto_hypervolume([[1.0, 3.0], [2.0, 1.0], [4.0, 0.0]], [4.0, 4.0]) == 7.0
    assert pareto_hypervolume(np.empty((0, 2)), [1.0, 1.0]) == 0.0
    # Three objectives: 0.5 + 0.25 - 0.125 = 0.625.
    assert pareto_hypervolume([[0.0, 0.0, 0.5], [0.5, 0.5, 0.0]], [1, 1, 1]) == pytest.approx(
        0.625, abs=1e-15
    )
    # A 40**3 cell-center grid errs by at most about one cell layer per box face.
    rows = default_rng(3).uniform(0.0, 1.0, size=(6, 3))
    centers = (np.arange(40) + 0.5) / 40.0
    grid = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), axis=-1).reshape(-1, 3)
    covered = np.any(np.all(rows[None, :, :] <= grid[:, None, :], axis=2), axis=1)
    measure = pareto_hypervolume(rows, [1.0, 1.0, 1.0])
    assert measure is not None
    assert measure == pytest.approx(np.mean(covered), abs=6 * 3 / 40)


def test_hypervolume_scaling_keeps_extreme_boxes_and_reports_overflow() -> None:
    """Power-of-two scaling keeps extreme boxes; an overflowed or lost measure is unavailable."""
    origin = [[0.0, 0.0, 0.0]]
    # Volume 2**-700 has the underflowing cross-section 2**-1200.
    assert pareto_hypervolume(origin, [2.0**-600, 2.0**-600, 2.0**500]) == 2.0**-700
    # Volume 2**700 has the overflowing cross-section 2**1200.
    assert pareto_hypervolume(origin, [2.0**600, 2.0**600, 2.0**-500]) == 2.0**700
    # A distance of 2e308 exceeds the float64 range.
    assert pareto_hypervolume([[-1e308, 0.0]], [1e308, 1.0]) is None
    # The covered area is about 2, but each small side scales to about 2**-1993 and is lost.
    assert pareto_hypervolume([[-1e300, -1e-300], [-1e-300, -1e300]], [0.0, 0.0]) is None


def test_invalid_hypervolume_inputs_raise_errors() -> None:
    """Hypervolume inputs and target options without a defined measure raise errors."""
    # A float64 value represents every integer up to 2**53 exactly, but not 2**53 + 1.
    with pytest.raises(ValueError, match="2\\*\\*53"):
        pareto_hypervolume(np.array([[2**53 + 1, 0]]), np.array([2**54, 1]))
    with pytest.raises(ValueError, match="one value per objective"):
        pareto_hypervolume([[0.0, 0.0]], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        pareto_hypervolume([[np.nan, 0.0]], [1.0, 1.0])
    with pytest.raises(ValueError, match="together"):
        ParetoSearchOptions(hypervolume_target=1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        ParetoSearchOptions(
            hypervolume_reference_point=np.array([1.0, 1.0]), hypervolume_target=0.0
        )
    with pytest.raises(ValueError, match="finite nonempty"):
        ParetoSearchOptions(
            hypervolume_reference_point=np.array([np.inf, 1.0]), hypervolume_target=1.0
        )
    problem = OptimizationProblem.from_bounds(_two_objectives, [[0.5]], [0.0], [1.0])
    with pytest.raises(ValueError, match="one value per objective"):
        pareto_search(
            problem,
            options=ParetoSearchOptions(
                population_size=4,
                max_iterations=1,
                rng=1,
                hypervolume_reference_point=np.array([1.0, 1.0, 1.0]),
                hypervolume_target=1.0,
            ),
        )


def test_unchanged_archive_converges_after_the_stall_count() -> None:
    """An unchanged archive ends the run as a CONVERGED success after the stall count."""
    # Both objectives equal x, so the start x = 0 is the unique best design and the
    # one-member archive never changes.
    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0], points[:, 0])), [[0.0]], [0.0], [1.0]
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=6,
            max_iterations=20,
            max_stall_iterations=3,
            archive_size_limit=1,
            rng=5,
        ),
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success and result.converged
    assert result.feasible
    assert result.n_iterations == 3
    assert_allclose(result.pareto_objectives, [[0.0, 0.0]], atol=0.0)
    assert result.final_hypervolume is None and result.objective_threshold is None


def test_pareto_records_keep_offspring_archive_change_and_stall_count() -> None:
    """Each generation record keeps its offspring, the archive change, and the stall count."""

    def objective(points: FloatArray) -> FloatArray:
        """Return the two ZDT1-type objectives of each row."""
        scale = 1.0 + points[:, 1]
        return np.column_stack((points[:, 0], scale * (1.0 - np.sqrt(points[:, 0] / scale))))

    def hausdorff(previous: FloatArray, current: FloatArray) -> float:
        """Return the Hausdorff distance, or +inf for unequal or empty row counts."""
        if previous.shape != current.shape or previous.shape[0] == 0:
            return float("inf")
        distances = np.linalg.norm(previous[:, None, :] - current[None, :, :], axis=2)
        return float(max(np.max(np.min(distances, axis=1)), np.max(np.min(distances, axis=0))))

    problem = OptimizationProblem.from_bounds(objective, np.empty((0, 2)), [0.0, 0.0], [1.0, 1.0])
    options = ParetoSearchOptions(
        population_size=12, offspring_size=6, max_iterations=8, rng=5, history_stride=1
    )
    result = pareto_search(problem, options=options)
    assert len(result.history) == result.n_iterations >= 2
    previous_stall: int | None = None
    for index, record in enumerate(result.history):
        assert record.offspring.shape == (6, 2)
        assert np.all(problem.bounds.contains(record.offspring))
        assert_allclose(record.offspring_objectives, objective(record.offspring), rtol=1e-15)
        if index:
            expected = hausdorff(
                result.history[index - 1].pareto_objectives, record.pareto_objectives
            )
            if np.isinf(expected):
                assert np.isposinf(record.front_change)
            else:
                assert_allclose(record.front_change, expected, rtol=1e-12, atol=0.0)
        stalled = record.front_change <= options.front_tolerance
        if previous_stall is not None:
            assert record.stall_iterations == (previous_stall + 1 if stalled else 0)
        else:
            assert record.stall_iterations == (1 if stalled else 0)
        previous_stall = record.stall_iterations


def test_hypervolume_target_stops_with_a_checked_success() -> None:
    """A reached hypervolume target stops the run with a checked success."""
    problem = OptimizationProblem.from_bounds(_two_objectives, [[0.0], [1.0]], [0.0], [1.0])
    reference = np.array([2.0, 2.0])
    # The endpoint starts alone cover 2 + 2 - 1 = 3 below (2, 2), so no generation runs.
    initial = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=6,
            max_iterations=50,
            rng=2,
            hypervolume_reference_point=reference,
            hypervolume_target=3.0,
        ),
    )
    assert initial.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert initial.success and initial.converged
    assert initial.n_iterations == 0
    assert initial.final_hypervolume is not None and initial.final_hypervolume >= 3.0
    # Two members hold only the endpoints; the target 3.5 needs interior front designs.
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=2,
            max_iterations=50,
            rng=2,
            hypervolume_reference_point=reference,
            hypervolume_target=3.5,
        ),
    )
    assert result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.success and result.converged
    assert 0 < result.n_iterations < 50
    assert result.history[-1].hypervolume is not None
    assert result.history[-1].hypervolume >= 3.5
    assert result.final_hypervolume is not None and result.final_hypervolume >= 3.5
    assert result.objective_threshold == 3.5
    assert_allclose(result.hypervolume_reference_point, reference, atol=0.0)


def test_final_check_below_the_target_withdraws_the_success() -> None:
    """A final check that lowers the hypervolume below the target withdraws the success."""
    checks = [0]

    def inequality(points: FloatArray) -> FloatArray:
        """Accept every row first, then reject the middle row in later calls."""
        checks[0] += 1
        residual = np.full((len(points), 1), -0.5)
        if checks[0] > 1:
            residual[np.isclose(points[:, 0], 0.5), 0] = 0.5
        return residual

    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0], 1.0 - points[:, 0])),
        [[0.0], [0.5], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=3,
            max_iterations=0,
            hypervolume_reference_point=np.array([1.5, 1.5]),
            hypervolume_target=1.4,
        ),
    )
    # The start rows cover 1.5 below (1.5, 1.5); without x = 0.5 the endpoints cover 1.25.
    assert result.status is OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
    # The final archive check does not change the loop stop.
    assert result.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert not result.success and not result.converged
    assert result.feasible
    assert result.pareto_designs.shape == (2, 1)
    assert result.final_hypervolume == pytest.approx(1.25, abs=1e-15)


@pytest.mark.parametrize(
    "options",
    [
        HypervolumeOptions(remove_contained_rows=True),
        HypervolumeOptions(incremental_three_objective_sweep=True),
        HypervolumeOptions(remove_contained_rows=True, incremental_three_objective_sweep=True),
    ],
)
def test_faster_hypervolume_forms_compute_the_same_measure(options: HypervolumeOptions) -> None:
    """Faster hypervolume forms match the slicing measure, also with ties and duplicates."""
    rows = [[0.0, 0.0, 0.5], [0.5, 0.5, 0.0]]
    assert pareto_hypervolume(rows, [1, 1, 1], options=options) == pytest.approx(0.625, abs=1e-15)
    rng = default_rng(11)
    for objective_count in (3, 4, 5):
        for _ in range(20):
            values = np.round(rng.uniform(0.0, 1.0, size=(12, objective_count)), 1)
            reference = np.full(objective_count, 1.05)
            expected = pareto_hypervolume(values, reference)
            assert expected is not None
            measure = pareto_hypervolume(values, reference, options=options)
            # The forms differ only in the order of floating-point terms.
            assert measure == pytest.approx(expected, rel=1e-13)


def test_hypervolume_forms_state_their_unavailable_measures() -> None:
    """Each hypervolume form reports a lost thin term as unavailable by its own rule."""
    # Distances are negated objectives. Box C (2**-40, 2**-1000, 0.5) lies inside the
    # cross-section of box B, so default slicing meets the subnormal term 2**-1030.
    contained = -np.array([[2.0**-30, 0.75, 0.9], [2.0**-40, 2.0**-1000, 0.5], [0.75, 0.5, 0.1]])
    origin = [0.0, 0.0, 0.0]
    # Without C, boxes B and D cover 0.0375 + 0.625 * 2**-30.
    expected = 0.0375 + 0.625 * 2.0**-30
    assert pareto_hypervolume(contained, origin) is None
    for options in (
        HypervolumeOptions(remove_contained_rows=True),
        HypervolumeOptions(incremental_three_objective_sweep=True),
    ):
        assert pareto_hypervolume(contained, origin, options=options) == pytest.approx(
            expected, rel=1e-12
        )
    # The area term 2**-600 * 2**-500 = 2**-1100 is lost in every form.
    thin = -np.array([[2.0**-600, 2.0**-500, 0.9], [0.75, 0.75, 0.5]])
    for options in (
        HypervolumeOptions(),
        HypervolumeOptions(remove_contained_rows=True),
        HypervolumeOptions(incremental_three_objective_sweep=True),
    ):
        assert pareto_hypervolume(thin, origin, options=options) is None
    with pytest.raises(TypeError, match="boolean"):
        HypervolumeOptions(remove_contained_rows=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="HypervolumeOptions"):
        ParetoSearchOptions(hypervolume_options=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "initial_designs",
    [[[0.2], [0.9]], [[0.7], [0.8], [0.9]]],
    ids=["mixed-start", "infeasible-start"],
)
def test_skipped_infeasible_objectives_keep_the_search_and_save_objective_rows(
    initial_designs: list[list[float]],
) -> None:
    """Skipping objectives at infeasible designs keeps a seeded search and saves objective rows."""
    objective_rows: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Return the objectives x**2 and (x - 1)**2 and log the evaluated rows."""
        objective_rows.append(points.copy())
        return np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1.0) ** 2))

    problem = OptimizationProblem.from_bounds(
        objective,
        initial_designs,
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    options = ParetoSearchOptions(
        population_size=len(initial_designs), max_iterations=40, rng=4, max_stall_iterations=100
    )
    # Selection reads only the violation of an infeasible design, so both runs make the same
    # draws. With seed 4 the infeasible start finds a feasible design after some generations.
    full = pareto_search(problem, options=options)
    objective_rows.clear()
    skipped = pareto_search(problem, options=replace(options, skip_infeasible_objectives=True))
    evaluated = np.vstack(objective_rows)
    assert np.all(evaluated <= 0.5 + 1e-6)
    assert skipped.counts.objective == evaluated.shape[0] < full.counts.objective
    assert skipped.counts.constraints == full.counts.constraints
    assert skipped.pareto_designs.shape[0] > 0
    np.testing.assert_array_equal(skipped.pareto_designs, full.pareto_designs)
    np.testing.assert_array_equal(skipped.pareto_objectives, full.pareto_objectives)
    np.testing.assert_array_equal(skipped.final_population, full.final_population)
    assert skipped.status is full.status
    for record_skipped, record_full in zip(skipped.history, full.history, strict=True):
        infeasible = record_full.population_violations > 0.0
        if record_skipped.population_objectives.shape[1] == 0:
            # No feasible design yet, so the objective column count is not known.
            assert np.all(infeasible)
            continue
        assert np.all(np.isnan(record_skipped.population_objectives[infeasible]))
        np.testing.assert_array_equal(
            record_skipped.population_objectives[~infeasible],
            record_full.population_objectives[~infeasible],
        )
        np.testing.assert_array_equal(record_skipped.nondominated, record_full.nondominated)


@pytest.mark.parametrize("offspring_sampling", ["per_child", "batched"])
def test_both_offspring_samplings_approximate_the_exact_front(offspring_sampling: str) -> None:
    """Per-child and batched offspring draws both approximate the known Pareto front."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1.0) ** 2)),
        [[0.5]],
        [0.0],
        [1.0],
    )
    for seed in range(3):
        result = pareto_search(
            problem,
            options=ParetoSearchOptions(
                population_size=20,
                max_iterations=20,
                rng=seed,
                offspring_sampling=offspring_sampling,  # type: ignore[arg-type]
            ),
        )
        # The archive is nondominated under the default front_tolerance of the search.
        assert np.all(nondominated_mask(result.pareto_objectives, tolerance=1e-6))
        measure = pareto_hypervolume(result.pareto_objectives, [1.0, 1.0])
        assert measure is not None
        # The front f2 = (1 - sqrt(f1))**2 dominates the area 5/6 below (1, 1).
        assert 5.0 / 6.0 - 0.005 < measure <= 5.0 / 6.0
