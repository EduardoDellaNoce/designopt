"""Check nondominated sorting, Pareto archives, and Pareto-search workflow policies.

Literal objective rows define Pareto front ranks independently of the ranking implementation.
Crowding distance measures normalized objective gaps between neighboring front members.
A capped archive removes the most crowded member. Feasible-start recovery keeps its own phase.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import (
    FeasibleStartOptions,
    LinearConstraints,
    MultiobjectiveOptimizationResult,
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    solve,
)
from designopt.point.methods.pareto_search import (
    _nondominated_ranks,
    nondominated_mask,
    pareto_search,
)
from designopt.point.problem import Bounds, EvaluationBudget
from designopt.point.results import OptimizationStatus


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _pareto_options(seed: int) -> ParetoSearchOptions:
    """Return a small repeatable Python Pareto-search configuration."""

    return ParetoSearchOptions(
        max_iterations=0,
        population_size=4,
        rng=default_rng(seed),
    )


def _two_objectives(points: np.ndarray) -> np.ndarray:
    """Return two smooth objectives for a bounded scalar design."""

    return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))


def _solve_pareto(
    problem: OptimizationProblem, **policies: object
) -> MultiobjectiveOptimizationResult:
    """Run seeded Pareto search through solve with the requested workflow options."""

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


def test_near_equal_pareto_vectors_have_an_acyclic_front() -> None:
    """Near-equal tradeoffs retain a nonempty aligned Pareto archive.

    Tolerance comparisons must not create a dominance cycle that removes every candidate.
    """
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
    """Return the objectives 2x - 1 and 1 - 2x times ``scale`` at x = 0, 0.1, 0.2, and 1."""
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
    """A three-member cap removes x = 0.1, the member with the smallest crowding distance.

    The objectives 2x - 1 and 1 - 2x span [-1, 1] times the scale. Normalized neighbor gaps give
    crowding 0.4 at x = 0.1 and 1.8 at x = 0.2 at every representable scale.
    """
    result = pareto_search(
        _scaled_linear_tradeoff(scale),
        options=ParetoSearchOptions(
            population_size=4, max_iterations=0, archive_size_limit=3, front_tolerance=0.0
        ),
    )
    np.testing.assert_allclose(np.sort(result.pareto_designs[:, 0]), [0.0, 0.2, 1.0], atol=1e-12)


def test_objective_span_above_float64_range_is_an_owned_error() -> None:
    """At scale 1e308 the finite objectives span 2e308, which the crowding distance rejects.

    The function raises ValueError because the objective span exceeds the float64 range.
    """
    with pytest.raises(ValueError, match="exceeds the float64 range"):
        pareto_search(
            _scaled_linear_tradeoff(1e308),
            options=ParetoSearchOptions(
                population_size=4, max_iterations=0, archive_size_limit=3, front_tolerance=0.0
            ),
        )


def test_pareto_search_returns_a_dedicated_nondominated_archive() -> None:
    """The bounded population route retains both extremes of a convex front."""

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
    """Archive usefulness and completed work are independent of retained generations.

    The run ends at its iteration budget, so the feasible archive is usable but not a success.
    """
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
    """Archive feasibility remains separate from the user's termination reason."""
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
    """Return the two-objective problem on [-2, 2] with a total callback-row budget."""
    return OptimizationProblem.from_bounds(
        _two_objectives,
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
        evaluation_budget=EvaluationBudget(total=total),
    )


def test_zero_budget_pareto_search_returns_the_initial_population_without_values() -> None:
    """A denied initial population gives MAX_EVALUATIONS, an empty archive, and no feasibility.

    No design was evaluated, so the result holds the projected initial population without
    objective columns or residuals, and ``feasible`` is None.
    """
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
    """A budget that admits only the initial population stops before the first generation.

    Four rows pay for the initial population of the unconstrained problem. The first offspring
    batch does not fit, so the run returns MAX_EVALUATIONS with the initial population and its
    archive. Without constraints the final check needs no callback row, so the archive stays
    qualified (``feasible`` True), but a budget stop is never a success.
    """
    result = pareto_search(
        _budgeted_pareto_problem(4),
        options=ParetoSearchOptions(population_size=4, max_iterations=3, rng=7),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.n_iterations == 0
    assert result.history == ()
    assert result.feasible is True
    assert result.final_population_objectives.shape == (4, 2)
    assert result.counts.objective == 4


def test_denied_final_archive_check_leaves_feasibility_unavailable() -> None:
    """A budget that denies the final archive check keeps the loop status in solver_status.

    Every population batch costs four objective rows and four constraint rows. Sixteen rows pay
    for the initial population and one generation, so the final check of the archive does not
    fit. The archive keeps its unchecked rows, ``feasible`` is None, ``status`` is
    MAX_EVALUATIONS, and ``solver_status`` keeps MAX_ITERATIONS, the loop termination.
    """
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
    """Previously accepted archive rows cannot survive a failed independent final check."""
    valid = True

    def inequality(points: np.ndarray) -> np.ndarray:
        """Change the model after its first population evaluation to expose stale evidence."""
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


def test_infeasible_initial_point_runs_and_retains_feasibility_phase() -> None:
    """Feasible-start recovery replaces an infeasible point before Pareto search."""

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
    """Every initial population row must satisfy the configured feasibility policy."""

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
    """Recovery moves the start into the linear inequality -x <= -0.7."""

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
    """Reject non-boolean policy values, including values that evaluate as true."""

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
    """A Pareto archive has no single design to select or to refine."""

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
