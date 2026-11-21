# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check nondominated sorting, Pareto archives, and Pareto-search workflow policies.

Literal objective rows define Pareto front ranks independently of the ranking implementation.
Crowding distance measures normalized objective gaps between neighboring front members.
A capped archive removes the most crowded member. Feasible-start recovery keeps its own phase.

Here, feasible means that the configured optimization constraints are satisfied.
"""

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
from designoptpy.point.methods.pareto_search import (
    HypervolumeOptions,
    _nondominated_ranks,
    nondominated_mask,
    pareto_hypervolume,
    pareto_search,
)
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import OptimizationStatus


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray] | None, optional
        Vectorized objective accepting shape (n_samples, 1). None selects x**2. The
        factory stores this callback without evaluating it.
    constraints : NonlinearConstraints | None, optional
        Optional nonlinear constraint provider; None adds no nonlinear constraints.

    Returns
    -------
    OptimizationProblem
        Scalar-design problem starting at zero in [-2, 2], with the selected objective
        and optional nonlinear constraints.

    Notes
    -----
    The scalar fixture uses [-2, 2] and start zero. Its default objective x**2 minimizes at
    zero.
    """
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _pareto_options(seed: int) -> ParetoSearchOptions:
    """Return a small repeatable Python Pareto-search configuration.

    Parameters
    ----------
    seed : int
        Integer seed for an independent NumPy generator.

    Returns
    -------
    ParetoSearchOptions
        Zero-iteration, four-member options using an independent seeded generator.

    Notes
    -----
    Zero iterations isolate initial archive and workflow behavior; a fresh generator owns
    all random state.
    """

    return ParetoSearchOptions(
        max_iterations=0,
        population_size=4,
        rng=default_rng(seed),
    )


def _two_objectives(points: FloatArray) -> FloatArray:
    """Return two smooth objectives for a bounded scalar design.

    Parameters
    ----------
    points : FloatArray
        Sample-major numerical design rows with the width required by the controlled model.

    Returns
    -------
    FloatArray
        Numerical result ``np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) **
        2))``.

    Notes
    -----
    For a real scalar coordinate x, the two columns are x**2 and (1 - x)**2; their minima
    differ.
    """

    return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))


def _solve_pareto(
    problem: OptimizationProblem,
    **policies: ParetoSearchOptions | FeasibleStartOptions | bool | str,
) -> MultiobjectiveOptimizationResult:
    """Run Pareto search through solve with the requested workflow options.

    Parameters
    ----------
    problem : OptimizationProblem
        Vector-objective problem supplied to the Pareto solver and workflow policies.
    policies : ParetoSearchOptions | FeasibleStartOptions | bool | str
        Workflow keyword policies forwarded to solve for this controlled Pareto run.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Pareto solver result with its archive and workflow feasibility evidence.

    Notes
    -----
    The dispatcher must return a multiobjective result for the Pareto route; scalar-only
    policies remain invalid.
    """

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
    """Strict tolerance, exact weak dominance, and duplicates determine these literal fronts.

    Regression: Dominance ranking must preserve literal fronts, duplicates, and row permutations.

    Parameters
    ----------
    objectives : list[list[float]]
        Sample-major objective vectors with literal expected Pareto-front ranks.
    tolerance : float
        Nonnegative dominance comparison tolerance for the supplied objective vectors.
        Cases: ``0.0``, ``0.75``, ``1e-06``.
    expected : list[int]
        Independent expected result supplied by the parametrized case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A point dominates only when its objective comparison meets the stated tolerance and
    strict-improvement rule.
    """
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

    Regression: Tolerance comparisons must not create a cycle that empties a valid Pareto front.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    """Return the objectives 2x - 1 and 1 - 2x times ``scale`` at x = 0, 0.1, 0.2, and 1.

    Parameters
    ----------
    scale : float
        Finite positive multiplier applied to both objective columns.

    Returns
    -------
    OptimizationProblem
        Bound-only scalar-design problem on [0, 1], with four initial rows and two
        oppositely sloped objective columns.

    Notes
    -----
    On [0, 1], increasing one objective decreases the other. Positive scaling preserves
    nondominance and normalized crowding gaps.
    """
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

    Regression: Objective-unit changes must not alter crowding-based archive removal.

    Parameters
    ----------
    scale : float
        Positive common multiplier of both linear tradeoff objective columns.
        Cases: ``1e-200``, ``1.0``, ``1e+200``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The objectives 2x - 1 and 1 - 2x span [-1, 1] times the scale. Normalized neighbor gaps
    give crowding 0.4 at x = 0.1 and 1.8 at x = 0.2 at every representable scale.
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

    Regression: An overflowing objective span must fail instead of corrupting archive distances.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    """The bounded population route retains both extremes of a convex front.

    Regression: Pareto search must return a nondominated archive without calling a budget stop
    convergence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The two squared-distance objectives trade off on [0, 1]; improving either endpoint
    worsens the other objective.
    """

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

    Regression: History caps must not change archive evidence or completed generation counts.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The run ends at its iteration budget, so the feasible archive is usable but not a
    success.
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
    """Archive feasibility remains separate from the user's termination reason.

    Regression: An empty feasible archive must not overwrite an explicit callback stop.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Termination cause and availability of feasible archive members describe different result
    properties.
    """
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
    """Return the two-objective problem on [-2, 2] with a total callback-row budget.

    Parameters
    ----------
    total : int
        Nonnegative total callback-row budget for the controlled optimization problem.
    constraints : NonlinearConstraints | None, optional
        Optional nonlinear constraint provider; None adds no nonlinear constraints.

    Returns
    -------
    OptimizationProblem
        Problem for objectives x**2 and (1 - x)**2, starting at zero in [-2, 2], with
        optional nonlinear constraints and the supplied total callback-row budget.

    Notes
    -----
    The total budget counts callback rows, not iterations. Adding constraints can increase
    the cost of each design batch.
    """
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

    Regression: A denied initial batch must not fabricate objective columns or feasibility.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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

    Regression: A denied offspring batch must preserve the last completed archive and budget status.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Four rows pay for the initial population of the unconstrained problem. The first
    offspring batch does not fit, so the run returns MAX_EVALUATIONS with the initial
    population and its archive. Without constraints the final check needs no callback row,
    so the archive stays qualified (``feasible`` True), but a budget stop is never a
    success.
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

    Regression: A denied final archive check must not claim feasibility or erase the loop
    termination status.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Every population batch costs four objective rows and four constraint rows. Sixteen rows
    pay for the initial population and one generation, so the final check of the archive
    does not fit. The archive keeps its unchecked rows, ``feasible`` is None, ``status`` is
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
    """Previously accepted archive rows cannot survive a failed independent final check.

    Regression: A changed final constraint model must remove archive rows that no longer pass.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Independent final residuals supersede earlier feasibility evidence for the returned
    archive.
    """
    valid = True

    def inequality(points: FloatArray) -> FloatArray:
        """Change the model after its first population evaluation to expose stale evidence.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.full((len(points), 1), residual)``.

        Notes
        -----
        The first call returns -0.5, then all later calls return 0.5. Final qualification must
        therefore reject earlier archive rows.
        """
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
    """A Pareto result reports the largest raw excess over its returned archive rows.

    Regression: the Pareto scalar is missing, or it reads rows that the final check removed.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The objectives ``(x, 1 - x)`` conflict on ``[0, 1]``, so every archive row is a tradeoff.
    The inequality ``0.6 - x <= 0`` with tolerance 0.05 keeps rows down to ``x = 0.55``, whose
    raw excess can reach 0.05. The test recomputes ``violation(0.0)`` at the returned rows and
    compares the largest value.
    """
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
    assert 0.0 <= expected <= 0.05


def test_infeasible_initial_point_runs_and_retains_feasibility_phase() -> None:
    """Feasible-start recovery replaces an infeasible point before Pareto search.

    Regression: Feasible-start recovery must retain its result and replace an infeasible start.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The inequality x >= 0.75 defines the recovered initial region independently of the two
    objective values.
    """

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
    """Without feasible_start, Pareto search keeps every supplied initial point.

    Regression: Disabled feasible-start recovery must preserve every supplied initial row.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without the optional recovery policy, the workflow passes the original population to the
    Pareto solver.
    """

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
    """Every initial population row must satisfy the configured feasibility policy.

    Regression: A feasible first seed must not hide an infeasible later seed.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The recovery policy applies to every supplied initial row rather than only the first.
    """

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
    """Recovery moves the start into the linear inequality -x <= -0.7.

    Regression: Feasible-start recovery must include linear constraints.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The row -x <= -0.7 requires x >= 0.7 before the search starts.
    """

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
    """Reject non-boolean policy values, including values that evaluate as true.

    Regression: Truthy nonboolean workflow policy values must fail type validation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Boolean policies accept actual booleans; feasible_start accepts its explicit options
    record.
    """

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
    """A Pareto archive has no single design to select or to refine.

    Regression: Scalar incumbent-selection and refinement policies must reject Pareto results.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A nondominated archive can contain many incomparable designs and has no single scalar
    incumbent to refine.
    """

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
    """The hypervolume is the measure of the union of the dominated boxes.

    No explicit inputs. The test returns None after comparing hand values and a grid count.

    Notes
    -----
    Two objectives: rows (1, 3) and (2, 1) with reference (4, 4) cover the rectangles 3x1 and
    2x3, which overlap in 2x1, so the area is 3 + 6 - 2 = 7. A row on the reference boundary
    adds nothing. Three objectives: rows (0, 0, 0.5) and (0.5, 0.5, 0) with reference (1, 1, 1)
    give 0.5 + 0.25 - 0.125 = 0.625. A random three-objective archive is compared with the
    covered fraction of a 40**3 cell-center grid, whose error is at most about one cell layer
    per box face.

    Regression: Prevent a sweep or slicing error that double counts or loses covered regions.
    """
    assert pareto_hypervolume([[1.0, 3.0], [2.0, 1.0]], [4.0, 4.0]) == 7.0
    assert pareto_hypervolume([[1.0, 3.0], [2.0, 1.0], [4.0, 0.0]], [4.0, 4.0]) == 7.0
    assert pareto_hypervolume(np.empty((0, 2)), [1.0, 1.0]) == 0.0
    assert pareto_hypervolume([[0.0, 0.0, 0.5], [0.5, 0.5, 0.0]], [1, 1, 1]) == pytest.approx(
        0.625, abs=1e-15
    )
    rows = default_rng(3).uniform(0.0, 1.0, size=(6, 3))
    centers = (np.arange(40) + 0.5) / 40.0
    grid = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), axis=-1).reshape(-1, 3)
    covered = np.any(np.all(rows[None, :, :] <= grid[:, None, :], axis=2), axis=1)
    measure = pareto_hypervolume(rows, [1.0, 1.0, 1.0])
    assert measure is not None
    assert measure == pytest.approx(np.mean(covered), abs=6 * 3 / 40)


def test_hypervolume_scaling_keeps_extreme_boxes_and_reports_overflow() -> None:
    """Exact power-of-two scaling keeps extreme boxes; an overflowed measure is unavailable.

    No explicit inputs. The test returns None after checking three extreme boxes.

    Notes
    -----
    The box with sides 2**-600, 2**-600, and 2**500 has the representable volume 2**-700,
    although its unscaled cross-section 2**-1200 underflows. The box with sides 2**600, 2**600,
    and 2**-500 has the volume 2**700, although its cross-section 2**1200 overflows. A distance
    of 2e308 exceeds the float64 range, so its measure is unavailable. The boxes 1e300 by 1e-300
    and 1e-300 by 1e300 cover about 2, but each small side is about 2**-1993 times the largest
    distance of its objective, so its scaled value is lost: the measure is unavailable, not 0.

    Regression: Prevent an intermediate underflow or overflow from changing a representable
    hypervolume, and an overflow or a lost contribution from passing as a finite measure.
    """
    origin = [[0.0, 0.0, 0.0]]
    assert pareto_hypervolume(origin, [2.0**-600, 2.0**-600, 2.0**500]) == 2.0**-700
    assert pareto_hypervolume(origin, [2.0**600, 2.0**600, 2.0**-500]) == 2.0**700
    assert pareto_hypervolume([[-1e308, 0.0]], [1e308, 1.0]) is None
    assert pareto_hypervolume([[-1e300, -1e-300], [-1e-300, -1e300]], [0.0, 0.0]) is None


def test_invalid_hypervolume_inputs_raise_errors() -> None:
    """Hypervolume inputs and target options reject values without a defined measure.

    No explicit inputs. The test returns None after checking each rejected input.

    Notes
    -----
    A float64 value represents every integer up to 2**53 exactly, but not 2**53 + 1. The target
    needs both the reference point and a positive finite target value.

    Regression: Prevent a silently rounded integer, a mismatched reference point, or an
    incomplete target from producing a misleading hypervolume or success test.
    """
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
    """An archive that stops changing ends the run with the convergence status of the search.

    No explicit inputs. The test returns None after one seeded run.

    Notes
    -----
    Both objectives equal x on [0, 1], and the start x = 0 is the unique best design. The archive
    keeps one row, so every generation changes it by zero. After three generations the stall
    rule fires. The archive stall is the convergence test of the search, so the status is
    CONVERGED, and the nonempty checked archive makes the run a success.

    Regression: Prevent the archive stall, the convergence test of the search, from reporting a
    stall status or no success at a feasible archive.
    """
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
    """Each generation record keeps its offspring, the archive change, and the stall count.

    No explicit inputs. The test returns None after one seeded run.

    Notes
    -----
    The two objectives ``x0`` and ``(1 + x1) * (1 - sqrt(x0 / (1 + x1)))`` on ``[0, 1]^2`` form
    a two-variable front of the ZDT1 type. Each generation evaluates ``offspring_size=6``
    children, so every record holds six offspring rows inside the bounds, and their objective
    rows equal the objective at these rows. The archive change of a record is the Hausdorff
    distance between the archive objective rows of the previous and of this record: the larger
    of the two largest nearest-neighbor distances, or infinity when the row counts differ or
    the previous archive is empty. The test computes it with NumPy from the records. The stall
    count grows by one for a change of at most ``front_tolerance`` and is zero otherwise.

    Regression: the record loses the offspring or reports another archive change than the stall
    test used.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return the two ZDT1-type objectives of each row.

        Parameters
        ----------
        points : FloatArray
            Design rows in ``[0, 1]^2``, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            Objective rows ``(x0, (1 + x1) * (1 - sqrt(x0 / (1 + x1))))``, shape (n_rows, 2).
        """
        scale = 1.0 + points[:, 1]
        return np.column_stack((points[:, 0], scale * (1.0 - np.sqrt(points[:, 0] / scale))))

    def hausdorff(previous: FloatArray, current: FloatArray) -> float:
        """Return the symmetric nearest-neighbor distance between two objective sets.

        Parameters
        ----------
        previous, current : FloatArray
            Archive objective rows, shapes (n_previous, 2) and (n_current, 2).

        Returns
        -------
        float
            Positive infinity for different row counts or an empty previous set; otherwise the
            Hausdorff distance in objective units.
        """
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
    """A reached hypervolume target stops the run with a checked success.

    No explicit inputs. The test returns None after two seeded runs.

    Notes
    -----
    The objectives x**2 and (1 - x)**2 trade off on [0, 1]. With the reference point (2, 2), the
    two endpoint start designs alone cover 2 + 2 - 1 = 3, and the complete front covers 4 - 1/6.
    The initial archive therefore reaches a target of 3, so no generation runs. With a
    two-member population, the initial archive holds only the endpoints. A target of 3.5 then
    needs interior front designs, so the run stops after some generations, before its iteration
    budget.

    Regression: Prevent a reached target from being ignored, or a success without a final
    hypervolume that reaches the target.
    """
    problem = OptimizationProblem.from_bounds(_two_objectives, [[0.0], [1.0]], [0.0], [1.0])
    reference = np.array([2.0, 2.0])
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
    """A final check that lowers the hypervolume below the target withdraws the success.

    No explicit inputs. The test returns None after one run.

    Notes
    -----
    The objectives are x and 1 - x. With the reference point (1.5, 1.5), the start rows x = 0,
    0.5, and 1 cover 0.75 + 0.5 + 0.25 = 1.5, so the initial archive reaches the target 1.4. The
    constraint model then fails x = 0.5 in the final check (residual 0.5 above zero only for that
    row), and the two remaining endpoint rows cover 1.25. This hypervolume is below the target,
    so the status is FINAL_OBJECTIVE_THRESHOLD_FAILED and success is False.

    Regression: Prevent a target success that the checked archive no longer reaches.
    """
    checks = [0]

    def inequality(points: FloatArray) -> FloatArray:
        """Accept every row first, then reject the middle row in later calls.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, 1).

        Returns
        -------
        FloatArray
            Residuals, shape (n_samples, 1): -0.5 in the first call; afterwards 0.5 for rows at
            x = 0.5 and -0.5 otherwise.
        """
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
    assert result.status is OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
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
    """Contained-row removal and the three-objective sweep give the slicing measure.

    Regression: A faster hypervolume form must not lose or double count covered regions, also
    with ties, duplicates, dominated rows, and more than three objectives.

    Parameters
    ----------
    options : HypervolumeOptions
        Faster form under test.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The hand value 0.625 is the measure of the boxes of (0, 0, 0.5) and (0.5, 0.5, 0) below
    (1, 1, 1): 0.5 + 0.25 - 0.125. Rounded random rows give ties and duplicates. The forms
    differ from the default only in the order of the floating-point terms, so the relative
    difference stays at rounding level.
    """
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
            assert measure == pytest.approx(expected, rel=1e-13)


def test_hypervolume_forms_state_their_unavailable_measures() -> None:
    """Each hypervolume form reports a lost thin term as unavailable by its own rule.

    Regression: A slice or area term below the normal float64 range must give None, and a
    contained box must not make the contained-row form unavailable.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The reference point is the origin, so each distance is the negated objective. In the first
    input, the box C with sides 2**-40, 2**-1000, and 0.5 lies inside the cross-section of the
    box B with sides 2**-30, 0.75, and 0.9. The default slicing measures the slice of C with the
    cross-section term 2**-1000 * 2**-30, below the normal range, so it gives None. Without the
    contained box, the measure is about 0.0375 + 0.625 * 2**-30 (boxes B and D, minus their
    overlap). In the second input, the box with sides 2**-600 and 2**-500 adds the area term
    2**-1100 in every form, so every form gives None.
    """
    contained = -np.array([[2.0**-30, 0.75, 0.9], [2.0**-40, 2.0**-1000, 0.5], [0.75, 0.5, 0.1]])
    origin = [0.0, 0.0, 0.0]
    expected = 0.0375 + 0.625 * 2.0**-30
    assert pareto_hypervolume(contained, origin) is None
    for options in (
        HypervolumeOptions(remove_contained_rows=True),
        HypervolumeOptions(incremental_three_objective_sweep=True),
    ):
        assert pareto_hypervolume(contained, origin, options=options) == pytest.approx(
            expected, rel=1e-12
        )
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
    """Skipping objectives at infeasible designs keeps the search and evaluates fewer rows.

    Regression: ``skip_infeasible_objectives`` must leave the designs, the survivors, and the
    archive of a seeded run unchanged, mark the skipped rows unavailable, and also handle a
    start without a feasible design, whose objective column count is not known yet.

    Parameters
    ----------
    initial_designs : list[list[float]]
        Initial designs; all of them are infeasible in the second case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The constraint ``x <= 0.5`` rejects part of each population. Selection reads only the
    violation of an infeasible design, so with this row-independent objective the seeded runs
    make the same draws and decisions. The objective counts only the feasible rows. With seed 4,
    the infeasible start finds its first feasible design after several generations.
    """
    objective_rows: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Return two conflicting objectives and record the evaluated rows.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, 1).

        Returns
        -------
        FloatArray
            Objectives ``(x**2, (x - 1)**2)``, shape (n_samples, 2).
        """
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
    """Per-child and batched offspring draws both approximate the known Pareto front.

    Regression: ``offspring_sampling='batched'`` must apply the same tournament, crossover, and
    mutation rules as the per-child draws, so that the search quality stays the same.

    Parameters
    ----------
    offspring_sampling : str
        ``"per_child"`` (default) or ``"batched"``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The objectives ``x**2`` and ``(x - 1)**2`` on ``[0, 1]`` have the front
    ``f2 = (1 - sqrt(f1))**2``. Up to the reference point (1, 1), it dominates the area
    ``integral of 2 * sqrt(f1) - f1`` over ``[0, 1]``, which is 5/6. A dense archive of 20
    generations covers it within 0.005 in seeded runs of both samplings.
    """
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
        assert 5.0 / 6.0 - 0.005 < measure <= 5.0 / 6.0
