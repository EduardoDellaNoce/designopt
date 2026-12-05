# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the penalty, augmented-Lagrangian, sequential linear and quadratic programming
(SLP, SQP), and method of moving asymptotes (MMA) constrained solvers.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import StationarityOptions
from designoptpy.point.differentiation import TWO_POINT_GRADIENT_STEP, DerivativePolicy
from designoptpy.point.evaluation import inverse_barrier, logarithmic_barrier
from designoptpy.point.line_search import BacktrackingOptions, backtracking_search
from designoptpy.point.methods.active_set import (
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designoptpy.point.methods.augmented_lagrangian import (
    AugmentedLagrangianIteration,
    AugmentedLagrangianOptions,
    augmented_lagrangian,
)
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.methods.method_of_moving_asymptotes import (
    MmaIteration,
    MmaOptions,
    MmaSubproblemResult,
    method_of_moving_asymptotes,
    mma_subproblem,
)
from designoptpy.point.methods.penalty_barrier import (
    PenaltyOptions,
    penalty_barrier,
    penalty_factor_update,
)
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designoptpy.point.methods.sequential_linear_programming import (
    SlpOptions,
    absolute_move_limits,
    relative_move_limits,
    sequential_linear_programming,
)
from designoptpy.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.options import QuasiNewtonOptions
from designoptpy.point.problem import (
    Bounds,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.program_models import LinearProgram, QuadraticProgram
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationCounts,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
)


def _equality_problem() -> OptimizationProblem:
    """Return min (x - 2)**2 subject to x = 1 on [-3, 3], started at 0."""
    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-3.0],
        upper=[3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Return min x**2 on [-2, 2] from 0, or the given objective and constraints."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return min (x - 2)**2 subject to x <= 1 on [0, 3] from 0.25; the optimum is x = 1."""

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


def test_equality_solution_and_multiplier_match_analytic_optimum() -> None:
    """The augmented Lagrangian reaches the equality optimum with multiplier two."""
    result = augmented_lagrangian(_equality_problem())
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=3e-6)
    # 2 (x - 2) + nu = 0 at x = 1 gives nu = 2.
    assert_allclose(result.history[-1].equality_multipliers, [2.0], atol=1e-5)
    # The start gradient is -4, so the threshold is the tolerance 1e-5 times max(1, 4).
    assert result.history[-1].stationarity_threshold == pytest.approx(4e-5, rel=1e-6)
    assert result.history[-1].stationarity <= result.history[-1].stationarity_threshold


def test_augmented_lagrangian_accepts_outward_infinite_bounds() -> None:
    """The augmented Lagrangian solves an equality problem on an unbounded box."""
    problem = replace(_equality_problem(), bounds=Bounds([-np.inf], [np.inf]))
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)


def test_augmented_lagrangian_result_reports_final_multipliers_without_history() -> None:
    """The result keeps the final multipliers and KKT residuals without retained history."""
    result = augmented_lagrangian(_equality_problem())
    assert result.status is OptimizationStatus.CONVERGED
    assert result.equality_multipliers is not None and result.inequality_multipliers is not None
    assert result.stationarity is not None and result.stationarity_threshold is not None
    # 2 (x - 2) + nu = 0 at x = 1 gives nu = 2; no inequality gives zero complementarity.
    assert_allclose(result.equality_multipliers, [2.0], rtol=0.0, atol=1e-4)
    assert result.inequality_multipliers.shape == (0,)
    assert result.stationarity <= result.stationarity_threshold
    assert result.complementarity == 0.0
    last = result.history[-1]
    assert isinstance(last, AugmentedLagrangianIteration)
    assert_array_equal(result.equality_multipliers, last.equality_multipliers)
    assert result.stationarity == last.stationarity
    assert result.stationarity_threshold == last.stationarity_threshold
    assert result.complementarity == last.complementarity

    unrecorded = augmented_lagrangian(
        _equality_problem(), options=AugmentedLagrangianOptions(history_limit=0)
    )
    assert unrecorded.history == ()
    assert unrecorded.equality_multipliers is not None
    assert_array_equal(unrecorded.equality_multipliers, result.equality_multipliers)
    assert unrecorded.stationarity == result.stationarity
    assert unrecorded.stationarity_threshold == result.stationarity_threshold
    assert unrecorded.complementarity == result.complementarity

    unstarted = augmented_lagrangian(
        _equality_problem(), options=AugmentedLagrangianOptions(max_iterations=0)
    )
    assert unstarted.equality_multipliers is not None
    assert unstarted.inequality_multipliers is not None
    # No outer iteration completes: zero start multipliers, unavailable KKT residuals.
    assert_array_equal(unstarted.equality_multipliers, [0.0])
    assert unstarted.inequality_multipliers.shape == (0,)
    assert unstarted.stationarity is None
    assert unstarted.stationarity_threshold is None
    assert unstarted.complementarity is None


def test_augmented_lagrangian_narrow_box_does_not_certify_a_nonstationary_design() -> None:
    """A box narrower than the tolerance cannot hide a large Lagrangian gradient."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: -points[:, 0],
        initial_design=[0.0],
        lower=[0.0],
        upper=[1e-8],
        constraints=NonlinearConstraints(
            inequality=lambda points: np.full((points.shape[0], 1), -1.0)
        ),
    )
    result = augmented_lagrangian(
        problem,
        options=AugmentedLagrangianOptions(max_iterations=2),
        inner_optimizer=lambda subproblem: quasi_newton(
            subproblem, options=QuasiNewtonOptions(max_iterations=0)
        ),
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    # x - clip(x - g) is only the box width 1e-8, but the projected gradient keeps
    # gradient units: its norm is one.
    assert result.history[-1].stationarity == pytest.approx(1.0, rel=1e-6)
    assert result.history[-1].stationarity_threshold == pytest.approx(1e-5, rel=1e-6)


def test_first_outer_step_records_penalty_used_and_multiplier_update() -> None:
    """The first outer record keeps the solved penalty and the updated multiplier."""
    result = augmented_lagrangian(
        _equality_problem(),
        options=AugmentedLagrangianOptions(max_iterations=1, initial_penalty=2.0),
    )
    record = result.history[0]
    assert_allclose(record.starting_point, [0.0], atol=1e-12)
    # (x - 2)**2 + (x - 1)**2 has its minimum 0.5 at x = 1.5. The residual 0.5 then
    # updates the multiplier to 0 + 2 * 0.5 = 1.
    assert_allclose(record.point, [1.5], atol=1e-5)
    assert_allclose(record.objective_value, 0.25, atol=1e-5)
    assert_allclose(record.starting_equality_multipliers, [0.0], atol=1e-12)
    assert_allclose(record.equality_multipliers, [1.0], atol=2e-5)
    assert_allclose(record.inner_result.objective_value, 0.5, atol=1e-5)
    assert not result.success
    with pytest.raises(ValueError):
        record.equality_multipliers[0] = 0.0


def test_subproblems_use_the_shifted_multiplier_objective() -> None:
    """Each inner objective matches the Powell-Hestenes-Rockafellar (PHR) shifted formula."""
    # For penalty r, inequality multiplier m, and equality multiplier e, the inner
    # objective adds (max(0, m + r*g)**2 - m**2) / (2*r) + e*h + r*h**2/2.
    probes: list[FloatArray] = []

    def inner(subproblem: OptimizationProblem) -> OptimizationResult:
        """Probe the subproblem objective at x = -2 and x = 1, then return a fixed candidate."""
        probes.append(np.asarray(subproblem.objective(np.array([[-2.0], [1.0]]))))
        target = 0.25 if len(probes) == 1 else 0.0
        start = replace(subproblem, initial_design=np.array([[target]]))
        return quasi_newton(start, options=QuasiNewtonOptions(max_iterations=0))

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.zeros(points.shape[0]),
        initial_design=[1.5],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: points, equality=lambda points: points
        ),
    )
    result = augmented_lagrangian(
        problem,
        options=AugmentedLagrangianOptions(max_iterations=2, initial_penalty=2.0),
        inner_optimizer=inner,
    )
    # The first inner result x = 0.25 updates m and e to 0 + 2 * 0.25 = 0.5.
    second = result.history[1]
    assert second.penalty == pytest.approx(2.0, abs=1e-12)
    assert_allclose(second.starting_inequality_multipliers, [0.5], atol=1e-12)
    assert_allclose(second.starting_equality_multipliers, [0.5], atol=1e-12)
    # Zero multipliers: x = -2 gives 0 + 2*4/2 = 4; x = 1 gives 2**2/4 + 2*1/2 = 2.
    assert_allclose(probes[0], [4.0, 2.0], atol=1e-12)
    # At x = -2, m + r*g = -3.5 < 0, so the inactive inequality adds only -m**2/(2*r).
    # x = -2 gives -0.5**2/4 + 0.5*(-2) + 2*4/2 = 2.9375.
    # x = 1 gives (2.5**2 - 0.5**2)/4 + 0.5*1 + 2*1/2 = 3.
    assert_allclose(probes[1], [2.9375, 3.0], atol=1e-12)


def test_active_and_inactive_inequalities_have_correct_multipliers() -> None:
    """An active inequality gets multiplier two and a slack inequality gets zero."""
    problem = replace(
        _equality_problem(),
        constraints=NonlinearConstraints(
            inequality=lambda points: np.column_stack((points[:, 0] - 1.0, -points[:, 0] - 1.0))
        ),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    # At x = 1 the objective gradient is -2, so the active upper row needs multiplier two.
    assert_allclose(result.history[-1].inequality_multipliers, [2.0, 0.0], atol=1e-5)
    assert result.history[-1].complementarity <= 1e-6


def test_mixed_constraints_and_box_stationarity() -> None:
    """An equality and an active box bound together give the optimum (0.5, 1)."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - [2.0, 3.0]) ** 2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-2.0, -2.0],
        upper=[2.0, 1.0],
        constraints=NonlinearConstraints(
            equality=lambda points: points[:, :1] - 0.5,
            inequality=lambda points: -points[:, 1:] - 1.0,
        ),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    # The equality fixes x0 = 0.5; x1 wants 3, but the box caps it at 1.
    assert_allclose(result.point, [0.5, 1.0], atol=1e-5)


def test_linear_and_nonlinear_constraints_are_both_enforced() -> None:
    """Linear and nonlinear constraints given together both restrict the optimum."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 2.0) ** 2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-3.0, -3.0],
        upper=[3.0, 3.0],
        linear_constraints=LinearConstraints(
            dimension=2,
            equality_matrix=np.array([[1.0, 0.0]]),
            equality_rhs=np.array([1.0]),
        ),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 1:] - 0.5),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0, 0.5], atol=1e-6)
    # x0 = 1 and x1 = 0.5 give the squared distance 1 + 2.25 to (2, 2).
    assert_allclose(result.objective_value, 3.25, atol=5e-6)


def test_inaccurate_inner_solver_cannot_claim_feasible_stagnation_as_success() -> None:
    """A frozen inner design that is feasible but not stationary does not converge."""
    problem = replace(
        _equality_problem(),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 2.5),
    )
    result = augmented_lagrangian(
        problem,
        options=AugmentedLagrangianOptions(max_iterations=3),
        inner_optimizer=lambda subproblem: quasi_newton(
            subproblem, options=QuasiNewtonOptions(max_iterations=0)
        ),
    )
    assert not result.success
    assert result.history[-1].constraint_violation <= 1e-12
    assert result.history[-1].stationarity > 1.0


def test_callback_and_sparse_history_keep_complete_outer_transitions() -> None:
    """The callback sees every outer solve, and sparse history keeps the last transition."""
    observed = []

    def stop(record: AugmentedLagrangianIteration) -> bool:
        """Record each outer transition and request a stop at the fourth."""
        observed.append(record)
        return len(observed) == 4

    result = augmented_lagrangian(
        _equality_problem(),
        options=AugmentedLagrangianOptions(history_stride=3, stop_callback=stop),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 4
    assert result.history[-1].iteration == 4
    # The fourth transition starts at the third accepted point.
    assert_allclose(result.history[-1].starting_point, observed[-2].point, atol=1e-12)


def test_accounting_includes_inner_solves_and_stationarity_probes() -> None:
    """Outer counts include the inner-solve and stationarity-probe rows of the callbacks."""
    counts = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows while evaluating (x - 2)**2."""
        counts["objective"] += points.shape[0]
        return (points[:, 0] - 2.0) ** 2

    def equality(points: FloatArray) -> FloatArray:
        """Count equality rows while evaluating x - 1."""
        counts["constraints"] += points.shape[0]
        return points[:, :1] - 1.0

    problem = replace(
        _equality_problem(),
        objective=objective,
        constraints=NonlinearConstraints(equality=equality),
    )
    result = augmented_lagrangian(problem, options=AugmentedLagrangianOptions(max_iterations=1))
    assert result.counts.objective == counts["objective"]
    assert result.counts.constraints == counts["constraints"]
    assert result.counts.objective > result.history[0].inner_result.counts.objective


@pytest.mark.parametrize(
    "name,value",
    [
        ("initial_penalty", 0.0),
        ("penalty_growth", 1.0),
        ("required_progress", 1.0),
        ("maximum_penalty", 1.0),
        ("gradient_step", float("nan")),
        ("constraint_tolerance", -1.0),
        ("history_stride", 0),
    ],
)
def test_augmented_lagrangian_rejects_invalid_controls(name: str, value: float) -> None:
    """Each invalid augmented-Lagrangian control raises an error that names the field."""
    with pytest.raises((ValueError, TypeError), match=name):
        AugmentedLagrangianOptions(**{name: value})


def test_zero_budget_preserves_initial_point_without_outer_history() -> None:
    """A zero outer budget returns the initial design and objective with no history."""
    result = augmented_lagrangian(
        _equality_problem(), options=AugmentedLagrangianOptions(max_iterations=0)
    )
    assert not result.success
    assert not result.history
    assert_allclose(result.point, [0.0], atol=1e-12)
    assert_allclose(result.objective_value, 4.0, atol=1e-12)


@pytest.mark.parametrize("status", [OptimizationStatus.STOPPED, OptimizationStatus.NUMERICAL_ERROR])
def test_explicit_inner_termination_propagates_to_outer_result(status: OptimizationStatus) -> None:
    """A stopped or numerically failed inner solve keeps its status in the outer result."""

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Return a zero-iteration quasi-Newton result with the requested status."""
        return replace(
            quasi_newton(problem, options=QuasiNewtonOptions(max_iterations=0)), status=status
        )

    result = augmented_lagrangian(_equality_problem(), inner_optimizer=inner)
    assert result.status is status
    assert not result.success
    assert result.n_iterations == 1


@pytest.mark.parametrize("candidate", [np.array([4.0]), np.array([np.nan]), np.array([1.0, 2.0])])
def test_invalid_inner_candidate_is_rejected(candidate: FloatArray) -> None:
    """An out-of-box, nonfinite, or wrong-width inner design raises an error."""

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Return a zero-iteration quasi-Newton result with the injected design."""
        return replace(
            quasi_newton(problem, options=QuasiNewtonOptions(max_iterations=0)), point=candidate
        )

    with pytest.raises(ValueError, match="inner_optimizer"):
        augmented_lagrangian(_equality_problem(), inner_optimizer=inner)


@pytest.mark.parametrize("fixed_point,success", [(1.0, True), (0.0, False)])
def test_all_fixed_box_requires_constraint_feasibility(fixed_point: float, success: bool) -> None:
    """A fully fixed box converges only when the fixed design meets the equality."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[fixed_point],
        lower=[fixed_point],
        upper=[fixed_point],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )
    result = augmented_lagrangian(problem, options=AugmentedLagrangianOptions(max_iterations=3))
    assert result.success is success


@pytest.mark.parametrize("solver", [penalty_barrier, augmented_lagrangian])
def test_outer_methods_preserve_unavailable_inner_derivative_counts(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Outer methods report unavailable inner derivative counts as None, not zero."""
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return a STOPPED result with unavailable derivative counts."""
        return OptimizationResult(
            problem=subproblem,
            point=np.array([0.0]),
            objective_value=0.0,
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
            status=OptimizationStatus.STOPPED,
            success=False,
            message="controlled stop",
            n_iterations=0,
            counts=EvaluationCounts(gradient=None, hessian=None),
        )

    kwargs = (
        {"base_optimizer": stopped} if solver is penalty_barrier else {"inner_optimizer": stopped}
    )
    result = solver(problem, **kwargs)
    assert result.status is OptimizationStatus.STOPPED
    assert result.counts.gradient is None
    assert result.counts.hessian is None


def test_penalty_stop_request_takes_priority_over_a_failed_inner_solve() -> None:
    """An outer stop request takes priority over a failed inner solve in the penalty method."""
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )

    def failed(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return a finite design with the status NUMERICAL_ERROR."""
        return OptimizationResult(
            problem=subproblem,
            point=np.array([0.0]),
            objective_value=0.0,
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
            status=OptimizationStatus.NUMERICAL_ERROR,
            success=False,
            message="controlled failure",
            n_iterations=0,
            counts=EvaluationCounts(),
        )

    result = penalty_barrier(
        problem,
        base_optimizer=failed,
        options=PenaltyOptions(stop_callback=lambda record: True),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 1


def test_penalty_controller_composes_with_base_optimizer() -> None:
    """The penalty method with a custom quasi-Newton base solver reaches the active bound."""

    def base_optimizer(problem: OptimizationProblem) -> OptimizationResult:
        """Solve a penalty subproblem with at most ten quasi-Newton iterations."""
        return quasi_newton(
            problem,
            options=QuasiNewtonOptions(max_iterations=10, objective_tolerance=1e-8),
        )

    result = penalty_barrier(
        _active_boundary_problem(),
        base_optimizer=base_optimizer,
        options=PenaltyOptions(
            initial_penalty_factor=0.5,
            max_iterations=8,
            tolerance=2e-3,
            update=lambda _initial, current, _iteration: current / 2.0,
        ),
    )
    assert result.point[0] <= (1.0 + 2e-2)
    assert result.final_constraints.feasible(2e-2)[0]
    assert result.n_iterations > 0
    assert_allclose(result.point, [1.0], atol=2e-2)
    assert_allclose(result.objective_value, 1.0, atol=4e-2)
    assert result.objective_value == pytest.approx((result.point[0] - 2.0) ** 2, abs=5e-11)
    assert result.objective_value < result.initial_objective_value
    assert result.final_constraints.violation()[0] < result.history[0].constraints.violation()[0]


def test_penalty_barrier_default_optimizer_makes_constrained_progress() -> None:
    """The penalty method with its default inner solver improves toward the optimum."""

    result = penalty_barrier(
        _active_boundary_problem(),
        options=PenaltyOptions(
            initial_penalty_factor=0.5,
            max_iterations=3,
            tolerance=2e-1,
            update=lambda _initial, current, _iteration: current / 2.0,
        ),
    )
    assert np.isfinite(result.objective_value)
    assert result.n_iterations > 0
    assert result.objective_value < result.initial_objective_value
    assert_allclose(result.point, [1.0], atol=0.2)
    assert result.final_constraints.feasible(0.2)[0]
    assert result.problem.bounds.contains(result.point)[0]
    assert result.objective_value == pytest.approx((result.point[0] - 2.0) ** 2, abs=5e-11)
    assert result.n_iterations <= 3
    assert result.status in (
        OptimizationStatus.MAX_ITERATIONS,
        OptimizationStatus.CONVERGED,
        OptimizationStatus.STALLED,
    )
    assert result.success == (
        result.status is OptimizationStatus.CONVERGED
        and bool(result.final_constraints.feasible(result.problem.constraint_tolerance)[0])
    )
    if result.status is OptimizationStatus.MAX_ITERATIONS:
        assert result.n_iterations == 3


def test_penalty_factor_update_has_the_analytic_value() -> None:
    """The penalty-factor schedule maps factors 10 and 5 at iteration 4 to 2.5."""

    assert penalty_factor_update(10.0, 5.0, 4) == pytest.approx(2.5, abs=1e-12)


@pytest.mark.parametrize("barrier", [False, True])
def test_penalty_equality_function_replaces_the_squared_equality_penalty(barrier: bool) -> None:
    """A custom equality penalty function replaces h**2 in penalty and barrier mode."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(equality=lambda x: x[:, :1] - 1.0),
    )
    # Without an inequality, barrier mode builds the same subproblem. It needs a base
    # optimizer that declares supports_infinite_objective.
    base_optimizer = partial(quasi_newton)
    base_optimizer.supports_infinite_objective = True  # type: ignore[attr-defined]
    cases = (
        # Factor 0.5: h**2 gives (x - 2)**2 + 2 (x - 1)**2 with minimum 2/3 at x = 4/3,
        # and h**4 gives (x - 2)**2 + 2 (x - 1)**4 with minimum 0.375 at x = 1.5.
        (PenaltyOptions(initial_penalty_factor=0.5, max_iterations=1), 4.0 / 3.0, 2.0 / 3.0),
        (
            PenaltyOptions(
                initial_penalty_factor=0.5,
                max_iterations=1,
                equality_penalty_function=lambda h: h**4,
            ),
            1.5,
            0.375,
        ),
    )
    for options, point, inner_value in cases:
        result = penalty_barrier(
            problem, base_optimizer=base_optimizer, options=options, barrier=barrier
        )
        assert_allclose(result.history[0].point, [point], atol=1e-4)
        assert result.history[0].inner_result.objective_value == pytest.approx(
            inner_value, abs=1e-6
        )
    with pytest.raises(TypeError, match="equality_penalty_function"):
        PenaltyOptions(equality_penalty_function=1.0)  # type: ignore[arg-type]


def test_stationarity_check_keeps_the_stricter_tolerance_of_combined_sources() -> None:
    """A loose nonlinear tolerance does not make a strict linear row active."""

    def keep_start(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return the subproblem start as its result."""
        return sampling_optimization(
            subproblem, options=SamplingOptions(points=subproblem.initial_design)
        )

    problem = OptimizationProblem(
        lambda points: points[:, 0],
        [[1e-4]],
        Bounds([-1.0], [1.0]),
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, :1] - 0.5, tolerance=1e-2
        ),
        # The start 1e-4 is far inside the linear row for its tolerance 1e-8, so descent
        # toward x = 0 remains. The frozen solver fires the stop rule; the check says STALLED.
        linear_constraints=LinearConstraints(1, [[-1.0]], [0.0], tolerance=1e-8),
    )
    result = penalty_barrier(
        problem, base_optimizer=keep_start, options=PenaltyOptions(max_iterations=2)
    )
    np.testing.assert_allclose(result.point, [1e-4], atol=0.0)
    assert result.status is OptimizationStatus.STALLED
    assert not result.success


def _keep_start(subproblem: OptimizationProblem) -> OptimizationResult:
    """Return the start of a penalty subproblem as its result (a frozen inner solver)."""
    return sampling_optimization(
        subproblem, options=SamplingOptions(points=subproblem.initial_design)
    )


_keep_start.supports_infinite_objective = True  # type: ignore[attr-defined]


def test_stationarity_simplex_controls_reach_the_verification_lp() -> None:
    """The simplex controls of StationarityOptions reach the check LP and reject bad values."""
    problem = OptimizationProblem(
        lambda x: 6e-7 * (x[:, 0] + x[:, 1]),
        [[0.0, 0.0]],
        Bounds([-1.0, -1.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda x: np.full((len(x), 1), -1.0)),
    )
    # The gradient infinity norm 6e-7 is below the tolerance 1e-6, but the reduced costs
    # -6e-7 are material, so the LP needs pivots: a zero budget gives STALLED.
    statuses = {}
    for budget in (100, 0):
        result = penalty_barrier(
            problem,
            base_optimizer=_keep_start,
            options=PenaltyOptions(
                max_iterations=2,
                stationarity=StationarityOptions(tolerance=1e-6, simplex_max_iterations=budget),
            ),
        )
        statuses[budget] = result.status
    assert statuses[100] is OptimizationStatus.CONVERGED
    assert statuses[0] is OptimizationStatus.STALLED
    assert "instead of an optimum" in result.message
    with pytest.raises(ValueError, match="simplex_max_iterations"):
        StationarityOptions(simplex_max_iterations=-1)
    with pytest.raises(ValueError, match="simplex_tolerance"):
        StationarityOptions(simplex_tolerance=0.0)
    with pytest.raises(ValueError, match="simplex_pivot_rule"):
        StationarityOptions(simplex_pivot_rule="steepest")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("design", "objective", "lower", "upper", "status"),
    [
        # -x on [0, 1e-8]: a unit direction descends, although the box is narrower than 1e-6.
        # 6e-7 (x0 + x1): the infinity norm 6e-7 < 1e-6 passes. A unit box would give -1.2e-6.
        ([2.5e-9], lambda x: -x[:, 0], [0.0], [1e-8], OptimizationStatus.STALLED),
        (
            [0.0, 0.0],
            lambda x: 6e-7 * (x[:, 0] + x[:, 1]),
            [-1.0, -1.0],
            [1.0, 1.0],
            OptimizationStatus.CONVERGED,
        ),
    ],
    ids=["narrow_box_is_not_stationary", "small_interior_gradient_is_stationary"],
)
def test_constrained_stationarity_measures_descent_over_the_unit_l1_ball(
    design: list[float],
    objective: Callable[[FloatArray], FloatArray],
    lower: list[float],
    upper: list[float],
    status: OptimizationStatus,
) -> None:
    """The final check measures descent over the unit L1 ball, independent of box width."""
    problem = OptimizationProblem(
        objective,
        [design],
        Bounds(lower, upper),
        NonlinearConstraints(inequality=lambda x: np.full((len(x), 1), -1.0)),
    )
    result = penalty_barrier(
        problem,
        base_optimizer=_keep_start,
        options=PenaltyOptions(max_iterations=2, stationarity=StationarityOptions(tolerance=1e-6)),
    )
    assert result.status is status
    assert result.success is (status is OptimizationStatus.CONVERGED)


@pytest.mark.parametrize(
    ("barrier_function", "first_subproblem_value"),
    [(logarithmic_barrier, 0.4), (inverse_barrier, 1.4)],
    ids=["natural_log", "inverse"],
)
def test_barrier_convergence_waits_for_the_duality_gap(
    barrier_function: Callable[[FloatArray], FloatArray], first_subproblem_value: float
) -> None:
    """Barrier continuation at a fixed design stops only when the duality gap is small."""
    problem = OptimizationProblem(
        lambda x: 0.1 * (x[:, 0] - 2.0) ** 2,
        [[0.0]],
        Bounds([0.0], [3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 1.0),
    )
    options = PenaltyOptions(barrier_function=barrier_function, stationarity=None)
    barrier = penalty_barrier(problem, base_optimizer=_keep_start, barrier=True, options=options)
    penalty = penalty_barrier(problem, base_optimizer=_keep_start, options=options)
    assert barrier.status is OptimizationStatus.CONVERGED
    # The residual -1 makes the gap equal the factor. Halving from 1 reaches 1e-6 at
    # 2**-20, the 21st subproblem. The first value is 0.4 plus the barrier value at -1.
    # Penalty mode stops at the second subproblem, the first with a solved predecessor.
    assert barrier.n_iterations == 21
    assert barrier.history[0].inner_result.objective_value == pytest.approx(
        first_subproblem_value, abs=1e-12
    )
    assert barrier.history[-1].duality_gap == pytest.approx(2.0**-20, rel=1e-6)
    assert penalty.status is OptimizationStatus.CONVERGED
    assert penalty.n_iterations == 2
    assert penalty.history[-1].duality_gap is None


def test_barrier_stationarity_keeps_a_nearby_inequality_active() -> None:
    """A barrier design just inside its inequality keeps that row active in the final check."""
    problem = OptimizationProblem(
        lambda x: 0.1 * (x[:, 0] - 2.0) ** 2,
        # The residual -5e-6 lies outside the activity tolerance 1e-6. The multiplier
        # estimate factor / 5e-6, about 0.19, exceeds 1e-3, so the row still counts as active.
        [[1.0 - 5e-6]],
        Bounds([0.0], [3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 1.0),
    )
    result = penalty_barrier(problem, base_optimizer=_keep_start, barrier=True)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert result.n_iterations == 21


def test_penalty_preserves_inner_stop_and_scalarizes_vectors_per_row() -> None:
    """The penalty method keeps an inner stop and sums vector objective columns per row."""
    problem = _bounded_problem(
        lambda points: np.column_stack((points[:, 0], 2 * points[:, 0])),
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Check the per-row sum x + 2x of the merit, then return a STOPPED result."""
        np.testing.assert_allclose(
            subproblem.objective(np.array([[0.0], [0.5]])), [0.0, 1.5], atol=1e-12
        )
        return OptimizationResult(
            problem=subproblem,
            point=np.array([0.0]),
            objective_value=0.0,
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
            status=OptimizationStatus.STOPPED,
            success=False,
            message="controlled stop",
            n_iterations=0,
            counts=EvaluationCounts(),
            history=(),
        )

    result = penalty_barrier(
        problem, base_optimizer=stopped, options=PenaltyOptions(max_iterations=3)
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 1
    assert result.history[0].inner_result.status is OptimizationStatus.STOPPED


@pytest.mark.parametrize(
    "base_optimizer",
    [steepest_descent, partial(differential_evolution)],
    ids=["finite_only_solver", "undeclared_wrapper"],
)
def test_barrier_rejects_undeclared_solver_before_model_work(
    base_optimizer: Callable[[OptimizationProblem], OptimizationResult],
) -> None:
    """Barrier mode rejects a solver without infinite-objective support before model work."""

    def objective(points: FloatArray) -> NoReturn:
        """Fail if model evaluation runs before the capability check."""
        raise AssertionError("model must not run for incompatible configuration")

    problem = OptimizationProblem(
        objective,
        [[0.2]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.8),
    )
    with pytest.raises(ValueError, match="base_optimizer"):
        penalty_barrier(problem, barrier=True, base_optimizer=base_optimizer)


def test_barrier_continuation_rejects_samples_and_retains_feasible_seed() -> None:
    """Barrier differential evolution keeps a feasible seed over infinite-merit samples."""
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda points: -points[:, :1]),
    )
    inner = partial(
        differential_evolution,
        options=DifferentialEvolutionOptions(population_size=4, max_iterations=0),
        sampling_function=lambda problem, count, generator, options: np.full((count, 1), -0.5),
    )
    # Zero generations: only comparison can reject the infinite transformed objectives.
    inner.supports_infinite_objective = True  # type: ignore[attr-defined]
    result = penalty_barrier(
        problem,
        base_optimizer=inner,
        barrier=True,
        options=PenaltyOptions(max_iterations=2, stationarity=None),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value == pytest.approx(0.25, abs=1e-12)
    assert bool(result.final_constraints.feasible()[0])
    assert np.any(np.isposinf(result.history[0].inner_result.initial_population_objectives))
    assert np.isfinite(result.history[0].inner_result.objective_value)


def test_default_barrier_solver_accepts_a_feasible_fixed_design() -> None:
    """The default solver accepts a barrier problem with a feasible fixed design."""
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([0.5], [0.5]),
        NonlinearConstraints(inequality=lambda points: -points[:, :1]),
    )
    result = penalty_barrier(
        problem,
        barrier=True,
        options=PenaltyOptions(max_iterations=1, stationarity=None),
    )
    assert result.objective_value == pytest.approx(0.25, abs=1e-12)
    assert bool(result.final_constraints.feasible()[0])


def test_slp_sqp_and_mma_make_feasible_progress() -> None:
    """SLP, SQP, and MMA reach the active-bound optimum x = 1 with objective one."""

    cases = (
        sequential_linear_programming(
            _active_boundary_problem(),
            options=SlpOptions(max_iterations=12, tolerance=2e-4, move_limit=0.5),
        ),
        sequential_quadratic_programming(
            _active_boundary_problem(), options=SqpOptions(max_iterations=12, tolerance=2e-4)
        ),
        method_of_moving_asymptotes(
            _active_boundary_problem(), options=MmaOptions(max_iterations=12, tolerance=2e-4)
        ),
    )
    for result in cases:
        assert result.point[0] <= (1.0 + 2e-3)
        assert result.point[0] >= (0.25 - 1e-9)
        assert result.objective_value < result.initial_objective_value
        assert result.final_constraints.feasible(2e-3).tolist() == [True]
        assert_allclose(result.point, [1.0], atol=2e-3)
        assert_allclose(result.objective_value, 1.0, atol=5e-3)


def test_slp_reaches_the_projection_onto_a_linear_constraint() -> None:
    """SLP reaches the projection (0, 1) of (1, 2) onto x + y = 1, with objective 2."""

    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.0, 0.0]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(inequality=lambda x: (x[:, 0] + x[:, 1] - 1.0).reshape(-1, 1)),
    )
    result = sequential_linear_programming(problem)
    assert result.status == OptimizationStatus.CONVERGED
    # Multiplier 2 exceeds the initial weight 1, so trials can leave the feasible set.
    # Steps along x + y = 1 have equal linearized merit; only the ratio test limits them.
    # A finite-difference residual near 8e-12 stops the halved move limits at
    # delta = 2**-18, so the design check allows 1e-5.
    assert_allclose(result.point, [0.0, 1.0], rtol=0.0, atol=1e-5)
    assert result.objective_value == pytest.approx(2.0, abs=1e-8)
    assert result.final_constraints.feasible(1e-8).tolist() == [True]


def test_slp_converges_when_small_lp_gains_add_up_past_the_simplex_certificate() -> None:
    """SLP converges when its inner LP stops on two immaterial gains that fail the certificate."""

    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2 + (x[:, 1] - 0.3) ** 2,
        [[0.0, 0.0]],
        Bounds([-1.0, -1.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda x: (x[:, 0] - 0.5).reshape(-1, 1)),
    )
    result = sequential_linear_programming(problem)
    assert result.status == OptimizationStatus.CONVERGED
    assert_allclose(result.point, [0.3, 0.3], rtol=0.0, atol=1e-3)


def test_slp_move_limit_function_overrides_built_in_selection() -> None:
    """A move-limit callback replaces the built-in move box of SLP."""

    def custom_move_limit(
        point: FloatArray,
        move_limit: float | FloatArray,
        lower: FloatArray,
        upper: FloatArray,
    ) -> Bounds:
        """Return the fixed move interval [0.25, 0.30] for any input."""
        return Bounds([0.25], [0.30])

    result = sequential_linear_programming(
        _active_boundary_problem(),
        options=SlpOptions(max_iterations=1, tolerance=2e-4, move_limit=0.5),
        move_limit_function=custom_move_limit,
    )
    # The decreasing model takes the upper end of the supplied interval.
    assert_allclose(result.point, [0.30], atol=1e-9)
    assert result.final_constraints.feasible()[0]


def test_absolute_move_limits_use_a_fraction_of_the_design_width() -> None:
    """Absolute move limits scale by the box width, relative limits by the design."""
    # Absolute: 0.1 * (8 - 2) = 0.6. Relative: 0.1 * max(5, 1) = 0.5.
    absolute = absolute_move_limits([5.0], 0.1, [2.0], [8.0])
    relative = relative_move_limits([5.0], 0.1, [2.0], [8.0])
    assert_allclose([absolute.lower[0], absolute.upper[0]], [4.4, 5.6], rtol=0.0, atol=1e-12)
    assert_allclose([relative.lower[0], relative.upper[0]], [4.5, 5.5], rtol=0.0, atol=1e-12)


def _unbounded_half_plane_problem() -> OptimizationProblem:
    """Return min (x0 - 2)**2 + (x1 + 1)**2 subject to x0 + x1 <= 0 on an unbounded box."""
    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2 + (points[:, 1] + 1.0) ** 2,
        initial_design=[0.0, 0.0],
        lower=[-np.inf, -np.inf],
        upper=[np.inf, np.inf],
        constraints=NonlinearConstraints(
            inequality=lambda points: (points[:, 0] + points[:, 1])[:, None]
        ),
    )


@pytest.mark.parametrize(
    "solver",
    [
        sequential_linear_programming,
        sequential_quadratic_programming,
        augmented_lagrangian,
        partial(penalty_barrier, base_optimizer=quasi_newton),
    ],
    ids=["slp", "sqp", "augmented_lagrangian", "penalty_quasi_newton"],
)
def test_constrained_methods_accept_outward_infinite_bounds(
    solver: Callable[[OptimizationProblem], ConstrainedOptimizationResult],
) -> None:
    """SLP, SQP, augmented Lagrangian, and penalty methods solve a problem without bounds."""
    result = solver(_unbounded_half_plane_problem())
    # The projection of (2, -1) onto x0 + x1 = 0.
    assert_allclose(result.point, [1.5, -1.5], atol=1e-4)
    assert result.feasible is True


def test_slp_absolute_move_limits_reject_an_infinite_width() -> None:
    """SLP absolute move limits reject an infinite design width."""
    with pytest.raises(ValueError, match="move box must be finite"):
        sequential_linear_programming(_unbounded_half_plane_problem(), relative_move_limit=False)


def test_slp_restores_an_equality_outside_the_first_move_box() -> None:
    """SLP restores an equality outside the first move box by raising the penalty weight."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [0.0],
        [0.0],
        [3.0],
        # The first move box from x = 0 reaches only 0.5, so no step meets the equality.
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 2.0),
    )
    result = sequential_linear_programming(problem)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-8)
    assert max(record.penalty_weight for record in result.history) > 1.0


def test_slp_solves_an_elastic_lp_whose_slope_rounds_above_the_penalty_weight() -> None:
    """Default SLP converges when an elastic reduced cost is negative at rounding level."""

    def jacobian(problem: OptimizationProblem, point: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the analytic Jacobian rows [2 x0, 2 x1] and [1, -1]."""
        return np.array([[2.0 * point[0], 2.0 * point[1]]]), np.array([[1.0, -1.0]])

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] + points[:, 1],
        [0.5, 0.5],
        [-3.0, -3.0],
        [3.0, 3.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, 0:1] ** 2 + points[:, 1:2] ** 2 - 2.0,
            equality=lambda points: points[:, 0:1] - points[:, 1:2],
        ),
    )
    # The numerical objective slope 1 + 5e-12 leaves the equality elastic variable a
    # reduced cost near -5e-12. Only a finite elastic bound lets the dual certificate hold.
    result = sequential_linear_programming(problem, jacobian_function=jacobian)
    assert result.subproblem_failure is None
    assert result.status is OptimizationStatus.CONVERGED
    assert_allclose(result.point, [-1.0, -1.0], atol=1e-6)


def test_slp_solves_an_elastic_lp_whose_bounded_elastic_cost_would_overflow() -> None:
    """Default SLP converges when an elastic bound times the penalty weight overflows."""
    problem = OptimizationProblem.from_bounds(
        lambda points: -points[:, 0],
        [0.0],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(equality=lambda points: 1e300 * points[:, :1]),
    )
    result = sequential_linear_programming(
        problem,
        # A bounded elastic column would scale its cost to 1e10 * 2e300, which overflows.
        options=SlpOptions(initial_penalty_weight=1e10),
        gradient_function=lambda scalar, point: np.array([-1.0]),
        jacobian_function=lambda problem, point: (np.empty((0, 1)), np.array([[1e300]])),
    )
    assert result.subproblem_failure is None
    assert result.status is OptimizationStatus.CONVERGED
    assert_array_equal(result.point, [0.0])


@pytest.mark.parametrize(
    "slope,violation_only_lps,elastic_lps,weight",
    [(1.0, 0, 1, 1.0), (-10.0, 1, 4, 100.0)],
)
def test_slp_solves_the_violation_only_lp_only_when_a_step_keeps_a_violation(
    slope: float, violation_only_lps: int, elastic_lps: int, weight: float
) -> None:
    """SLP solves the violation-only LP only when a step keeps a linearized violation."""
    # From x = 1 in the box [0.5, 1.5], slope 1 steps to 0.5 and clears the violation.
    # Slope -10 steps to 1.5; the violation-only LP finds 0.5, and the weight rises to 100.
    programs: list[LinearProgram] = []

    def recording_solver(program: LinearProgram) -> OptimizationResult:
        """Record one elastic LP and solve it with the default simplex."""
        programs.append(program)
        return simplex(
            program.linear,
            program.constant,
            program.inequality_matrix,
            program.inequality_rhs,
            program.equality_matrix,
            program.equality_rhs,
            program.bounds.lower,
            program.bounds.upper,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: slope * points[:, 0],
        [1.0],
        [-3.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    result = sequential_linear_programming(
        problem, options=SlpOptions(max_iterations=1), linear_solver=recording_solver
    )
    # The violation-only program has no objective cost on the step variable.
    assert sum(program.linear[0] == 0.0 for program in programs) == violation_only_lps
    assert len(programs) == elastic_lps == result.counts.subproblems
    assert result.history[0].penalty_weight == weight
    assert_allclose(result.point, [0.5], atol=1e-12)


def test_slp_impossible_constraint_stops_infeasible_at_a_zero_step() -> None:
    """SLP reports INFEASIBLE, not success, at a zero step under an impossible constraint."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        # The elastic LP absorbs the constant violation 1, so SLP minimizes x**2 to x = 0.
        constraints=NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1))),
    )
    result = sequential_linear_programming(problem)
    assert result.status == OptimizationStatus.INFEASIBLE
    assert not result.success
    assert_allclose(result.point, [0.0], atol=1e-12)


def test_slp_inner_pivot_limit_is_a_subproblem_failure() -> None:
    """An LP pivot limit stops SLP with NUMERICAL_ERROR, not with an outer budget stop."""

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 2.0) ** 2,
        np.array([0.0]),
        np.array([-3.0]),
        np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 1.0),
    )
    result = sequential_linear_programming(
        problem,
        options=SlpOptions(max_iterations=5, simplex_options=SimplexOptions(max_iterations=0)),
    )
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.budget_exhausted
    assert result.n_iterations == 0
    assert result.subproblem_failure is not None
    assert result.subproblem_failure.status is OptimizationStatus.MAX_ITERATIONS
    assert result.message.startswith("SLP subproblem failed at iteration 1: max_iterations: ")


@pytest.mark.parametrize(
    "solver",
    [
        sequential_quadratic_programming,
        method_of_moving_asymptotes,
        sequential_linear_programming,
        partial(penalty_barrier, base_optimizer=quasi_newton),
    ],
)
def test_constrained_local_objective_probes_call_no_constraint_callback(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Objective derivative probes and objective evaluations do not call the constraints."""
    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [[0.0]],
        Bounds([-2.0], [2.0]),
        NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    # The analytic Jacobian removes constraint probes. A constraint call at each objective
    # probe would make the constraint count at least the objective count.
    result = solver(problem, jacobian_function=lambda _, point: (np.ones((1, 1)), np.empty((0, 1))))
    assert result.success
    np.testing.assert_allclose(result.point, [0.5], atol=1e-6)
    assert result.objective_value == pytest.approx(0.25, abs=1e-6)
    assert result.counts.constraints < result.counts.objective


def test_numerical_constraint_jacobian_evaluates_each_probe_design_once() -> None:
    """A numerical Jacobian adds two probe designs per variable, each evaluated once."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.5, 0.5]],
        Bounds([0.0, 0.0], [2.0, 2.0]),
        NonlinearConstraints(
            inequality=lambda x: x[:, :1] + x[:, 1:] - 2.0,
            equality=lambda x: x[:, :1] - x[:, 1:],
        ),
    )
    one_step = SlpOptions(max_iterations=1)
    numerical = sequential_linear_programming(problem, options=one_step)
    analytic = sequential_linear_programming(
        problem,
        options=one_step,
        jacobian_function=lambda _, point: (np.array([[1.0, 1.0]]), np.array([[1.0, -1.0]])),
    )
    for result in (numerical, analytic):
        np.testing.assert_allclose(result.point, [1.0, 1.0], atol=1e-6)
        assert result.feasible
    # The linear constraints give the same SLP trial either way. Central stencils add
    # 2 probes x 2 variables x 2 callbacks.
    assert numerical.counts.constraints - analytic.counts.constraints == 2 * 2 * 2


def test_constrained_stationarity_uses_scalarized_vector_objective() -> None:
    """Final stationarity uses the same column sum of a vector objective as the solve."""
    problem = OptimizationProblem(
        # The columns sum to x, which has no feasible descent at the lower bound 0.
        lambda x: np.column_stack((-x[:, 0], 2.0 * x[:, 0])),
        [[0.0]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: np.full((len(x), 1), -1.0)),
    )
    result = sequential_linear_programming(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [0.0], atol=1e-8)
    assert result.objective_value == pytest.approx(0.0, abs=1e-8)


def test_final_stationarity_preserves_selected_derivative_providers() -> None:
    """Final stationarity uses the supplied gradient, not a finite-difference estimate."""
    constraints = NonlinearConstraints(inequality=lambda points: points[:, 0] - 1)
    problem = _bounded_problem(lambda points: points[:, 0], constraints)
    result = sequential_linear_programming(
        problem,
        options=SlpOptions(
            max_iterations=1,
            derivative_policy=DerivativePolicy(gradient_step=1e-3),
        ),
        convergence_function=lambda *args, **known: True,
        gradient_function=lambda objective, point: np.zeros(1),
        jacobian_function=lambda problem, point: (np.ones((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success


def test_native_constrained_zero_iterations_preserve_an_honest_budget_result() -> None:
    """A zero SQP or MMA budget evaluates the start without claiming optimality."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, 0] - 1.0),
    )
    for solver, controls in (
        (sequential_quadratic_programming, SqpOptions),
        (method_of_moving_asymptotes, MmaOptions),
    ):
        result = solver(problem, options=controls(max_iterations=0))
        assert result.n_iterations == 0
        assert result.budget_exhausted
        assert result.feasible
        assert not result.success
        assert not result.converged
        np.testing.assert_allclose(result.point, [0.5], atol=1e-9)


def test_default_sqp_safeguards_indefinite_hessian_and_reaches_a_bounded_optimum() -> None:
    """Default SQP shifts an indefinite Hessian to a bound optimum; strict mode rejects it."""
    problem = OptimizationProblem(
        lambda x: -(x[:, 0] ** 2),
        [[0.5]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), -1.0)),
    )
    # The Hessian -2 is shifted to the floor 1e-8, a shift of about 2.
    result = sequential_quadratic_programming(problem, options=SqpOptions(max_iterations=5))
    assert result.success
    assert result.feasible
    assert result.objective_value == pytest.approx(-1.0, abs=1e-6)
    assert abs(result.point[0]) == pytest.approx(1.0, abs=1e-6)
    assert result.curvature_modification_count >= 1
    assert result.maximum_curvature_shift == pytest.approx(2.0, abs=1e-6)
    assert result.history[0].curvature_shift == pytest.approx(2.0, abs=1e-6)
    with pytest.raises(ValueError, match="positive semidefinite"):
        sequential_quadratic_programming(
            problem, options=SqpOptions(max_iterations=5, curvature_policy="strict")
        )


def test_sqp_rejected_merit_search_keeps_the_design_and_stops() -> None:
    """A rejected SQP merit search keeps the design and stops without convergence."""

    def reject(
        merit: Callable[[FloatArray], float],
        point: FloatArray,
        direction: FloatArray,
        maximum: float,
        *,
        starting_value: float,
        directional_derivative: float,
    ) -> LineSearchResult:
        """Return the full step, but report that the search rejected it."""
        return LineSearchResult(step_size=maximum, iterations=(), converged=False)

    problem = _active_boundary_problem()
    result = sequential_quadratic_programming(problem, line_search_function=reject)
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success
    assert_allclose(result.point, [0.25], atol=0.0)
    assert result.history[0].step_size == 0.0
    # The step reaches x = 1 with multiplier 2; the merit weight is 2 + max(1, 2) = 4.
    assert_allclose(result.history[0].inequality_weights, [4.0], atol=1e-5)


@pytest.mark.parametrize(
    "qp_status,sqp_status",
    [
        (OptimizationStatus.MAX_ITERATIONS, OptimizationStatus.NUMERICAL_ERROR),
        (OptimizationStatus.UNBOUNDED, OptimizationStatus.NUMERICAL_ERROR),
        (OptimizationStatus.INFEASIBLE, OptimizationStatus.NO_FEASIBLE_STEP),
    ],
)
def test_sqp_failed_subproblem_keeps_its_result_without_a_budget_signal(
    qp_status: OptimizationStatus, sqp_status: OptimizationStatus
) -> None:
    """A failed SQP step subproblem stops the run with its own status, not a budget stop."""
    # Only an infeasible linearization means NO_FEASIBLE_STEP. A quadratic-program (QP)
    # iteration limit or unbounded QP is not an SQP budget stop or unbounded objective.
    failures: list[QuadraticProgrammingResult] = []

    def failing_solver(program: QuadraticProgram, start: FloatArray) -> QuadraticProgrammingResult:
        """Solve the step program, then report it as failed with the requested status."""
        failed = replace(
            solve_quadratic_program(program, start),
            status=qp_status,
            solver_status=qp_status,
            success=False,
            message="fixture failure",
        )
        failures.append(failed)
        return failed

    result = sequential_quadratic_programming(
        _active_boundary_problem(), quadratic_solver=failing_solver
    )
    assert result.status is sqp_status
    assert not result.success
    assert not result.budget_exhausted
    assert result.n_iterations == 0
    assert_allclose(result.point, [0.25], atol=0.0)
    assert result.subproblem_failure is failures[0]
    assert result.message == (
        f"SQP subproblem failed at iteration 1: {qp_status.value}: fixture failure"
    )


def test_sqp_backtracking_restores_a_linear_equality_with_default_subsolver() -> None:
    """SQP backtracking with strict merit weights restores a linear equality."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(equality=lambda x: x[:, 0] - 1.0),
    )
    result = sequential_quadratic_programming(
        problem, options=SqpOptions(max_iterations=5), line_search_function=backtracking_search
    )
    assert result.feasible
    assert result.success
    np.testing.assert_allclose(result.point, [1.0], atol=1e-6)


def test_sqp_bfgs_iterates_do_not_depend_on_callback_output_buffer_reuse() -> None:
    """SQP BFGS iterates do not change when callbacks overwrite one output buffer."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 0.5 * points[:, 0] ** 2 + 2.0 * points[:, 1] ** 2,
        [1.0, 1.0],
        [-5.0, -5.0],
        [5.0, 5.0],
        constraints=NonlinearConstraints(
            equality=lambda points: points[:, 0] ** 2 + points[:, 1] - 2.0
        ),
    )

    def iterates(reuse: bool) -> FloatArray:
        """Run two SQP BFGS iterations and return the recorded designs."""
        gradient_buffer = np.zeros(2)
        jacobian_buffer = np.zeros((1, 2))

        def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
            """Return the exact gradient (x, 4 y) in the shared buffer or a copy."""
            gradient_buffer[:] = [point[0], 4.0 * point[1]]
            return gradient_buffer if reuse else gradient_buffer.copy()

        def jacobian(
            problem: OptimizationProblem, point: FloatArray
        ) -> tuple[FloatArray, FloatArray]:
            """Return no inequality rows and the equality row (2 x, 1)."""
            jacobian_buffer[:] = [[2.0 * point[0], 1.0]]
            return np.empty((0, 2)), jacobian_buffer if reuse else jacobian_buffer.copy()

        def tenth_step(
            merit: Callable[[FloatArray], float],
            point: FloatArray,
            direction: FloatArray,
            maximum: float,
            *,
            starting_value: float,
            directional_derivative: float,
        ) -> LineSearchResult:
            """Accept a fixed step 0.1, so the second step depends on the BFGS update."""
            return LineSearchResult(step_size=min(0.1, maximum), iterations=(), converged=True)

        result = sequential_quadratic_programming(
            problem,
            options=SqpOptions(max_iterations=2, use_bfgs=True, tolerance=0.0),
            gradient_function=gradient,
            jacobian_function=jacobian,
            line_search_function=tenth_step,
        )
        return np.array([record.point for record in result.history])

    assert_allclose(iterates(reuse=True), iterates(reuse=False), rtol=0.0, atol=0.0)


def test_failed_linearized_step_does_not_certify_nonlinear_infeasibility() -> None:
    """A failed linearized SQP step gives NO_FEASIBLE_STEP, not certified infeasibility."""
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] ** 2 + 1)
    )
    result = sequential_quadratic_programming(
        problem,
        options=SqpOptions(max_iterations=1),
        gradient_function=lambda objective, point: np.zeros(1),
        jacobian_function=lambda problem, point: (np.zeros((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


def test_default_mma_handles_multiple_inequalities_and_equalities() -> None:
    """Default MMA reaches the analytic optimum with two inequalities and one equality."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2 + (x[:, 1] - 0.7) ** 2,
        [[0.5, 0.5]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(
            inequality=lambda x: np.column_stack((x[:, 0] - 0.8, x[:, 1] - 0.9)),
            equality=lambda x: np.sum(x, axis=1) - 0.8,
        ),
    )
    result = method_of_moving_asymptotes(problem, options=MmaOptions(max_iterations=100))
    assert result.feasible
    assert result.objective_value == pytest.approx(0.02, abs=1e-5)
    # The projection of (0.3, 0.7) onto x + y = 0.8 (objective 0.02); both rows are slack.
    np.testing.assert_allclose(result.point, [0.2, 0.6], atol=3e-3)
    assert np.sum(result.point) == pytest.approx(0.8, abs=1e-6)


def test_mma_fixed_coordinate_matches_the_free_problem_without_invalid_arithmetic() -> None:
    """An irrelevant fixed coordinate changes neither the MMA result nor its arithmetic."""
    constraints = NonlinearConstraints(inequality=lambda x: np.full(len(x), -1.0))
    free = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2, [[0.8]], Bounds([0.0], [1.0]), constraints
    )
    fixed = OptimizationProblem(
        lambda x: (x[:, 1] - 0.3) ** 2, [[7.0, 0.8]], Bounds([7.0, 0.0], [7.0, 1.0]), constraints
    )
    with np.errstate(divide="raise", invalid="raise"):
        a = method_of_moving_asymptotes(free, options=MmaOptions(max_iterations=3))
        b = method_of_moving_asymptotes(fixed, options=MmaOptions(max_iterations=3))
    assert b.point[0] == pytest.approx(7.0, abs=1e-9)
    assert b.objective_value == pytest.approx(a.objective_value, abs=1e-6)
    assert b.objective_value < 0.25
    assert b.status is a.status


def test_mma_interior_optimum_converges_with_regularized_approximation() -> None:
    """Default MMA converges to an optimum strictly inside its move bounds."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2,
        [[0.8]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.9),
    )
    # Near the optimum the approximation curvature is about 4 * raa0 / (w * d), with w = 1
    # and d >= 0.01. It exceeds half the objective curvature 2 when raa0 > 2.5e-3.
    result = method_of_moving_asymptotes(problem)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.converged
    np.testing.assert_allclose(result.point, [0.3], atol=1e-4)
    assert result.objective_value == pytest.approx(0.0, abs=1e-8)


def test_mma_records_reproduce_the_reciprocal_approximation() -> None:
    """Each MMA record holds reciprocal coefficients that match value and gradient."""

    def objective(rows: FloatArray) -> FloatArray:
        """Return the squared distance of each row to (0.3, 0.6)."""
        return (rows[:, 0] - 0.3) ** 2 + (rows[:, 1] - 0.6) ** 2

    def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Return the exact objective gradient."""
        return np.array([2.0 * (point[0] - 0.3), 2.0 * (point[1] - 0.6)])

    def jacobian(problem: OptimizationProblem, point: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the inequality Jacobian [[1, 1]] and an empty equality Jacobian."""
        return np.array([[1.0, 1.0]]), np.empty((0, 2))

    problem = OptimizationProblem(
        objective,
        [[0.5, 0.5]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, 0] + x[:, 1] - 1.5),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(max_iterations=3),
        gradient_function=gradient,
        jacobian_function=jacobian,
    )
    assert result.history
    # Record k is built at the design before it. Its rows satisfy
    # r + sum(p / (U - x) + q / (x - L)) = f(x) and p / (U - x)**2 - q / (x - L)**2 = df.
    before = np.array([0.5, 0.5])
    for record in result.history:
        assert isinstance(record, MmaIteration)
        assert record.positive_coefficients is not None
        assert record.negative_coefficients is not None
        assert record.constant is not None
        upper = record.upper_asymptote - before
        lower = before - record.lower_asymptote
        values = record.constant + np.sum(
            record.positive_coefficients / upper + record.negative_coefficients / lower, axis=1
        )
        expected_values = [float(objective(before[None, :])[0]), before[0] + before[1] - 1.5]
        assert_allclose(values, expected_values, rtol=0.0, atol=1e-12)
        slopes = record.positive_coefficients / upper**2 - record.negative_coefficients / lower**2
        expected_slopes = np.vstack((gradient(lambda x: 0.0, before), [[1.0, 1.0]]))
        assert_allclose(slopes, expected_slopes, rtol=0.0, atol=1e-12)
        before = record.point


def test_mma_all_fixed_coordinates_have_a_finite_stationary_result() -> None:
    """A fully fixed MMA problem converges at its feasible design with a finite objective."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 2.0) ** 2,
        [[7.0]],
        Bounds([7.0], [7.0]),
        NonlinearConstraints(inequality=lambda x: -np.ones(len(x))),
    )
    with np.errstate(divide="raise", invalid="raise"):
        result = method_of_moving_asymptotes(problem, options=MmaOptions(max_iterations=2))
    assert result.feasible and result.converged
    np.testing.assert_allclose(result.point, [7.0], atol=1e-9)
    assert result.objective_value == pytest.approx(25.0, abs=1e-9)


def test_mma_asymptote_distances_stay_within_their_bounds() -> None:
    """MMA clamps an initial asymptote fraction of 5 widths to the largest distance."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2,
        [[0.8]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.9),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(
            max_iterations=1,
            initial_asymptote_fraction=5.0,
            asymptote_distance_bounds=(0.01, 1.0),
        ),
    )
    # The design 0.8 and the largest distance of one width give -0.2 and 1.8.
    np.testing.assert_allclose(result.history[0].lower_asymptote, [-0.2], atol=1e-15)
    np.testing.assert_allclose(result.history[0].upper_asymptote, [1.8], atol=1e-15)


def test_mma_asymptote_controls_accept_both_endpoints_of_their_domains() -> None:
    """MMA accepts the asymptote-control endpoints and rejects values outside the domains."""
    MmaOptions(asymptote_update=1.0, asymptote_relaxation_exponent=0.0)
    for name, value in (
        ("asymptote_update", 0.0),
        ("asymptote_update", 1.5),
        ("asymptote_relaxation_exponent", -1.0),
    ):
        with pytest.raises(ValueError, match=name):
            MmaOptions(**{name: value})


def test_mma_impossible_constraint_keeps_a_feasible_subproblem() -> None:
    """An impossible constraint keeps every MMA subproblem feasible and reports infeasibility."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: np.ones((len(x), 1))),
    )
    options = MmaOptions(max_iterations=5)
    result = method_of_moving_asymptotes(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.feasible
    assert result.objective_value < result.initial_objective_value
    # g = 1 has zero gradient, so p = rho (U - x_k)**2 and q = rho (x_k - L)**2. Away
    # from x_k the approximation rises by rho (x - x_k)**2 (U - L) / ((U - x)(x - L)).
    # The cost 1000 * y makes y equal that approximated violation.
    expansion_point = result.history[-2].point[0]
    last = result.history[-1]
    assert isinstance(last, MmaIteration)
    assert last.subproblem is not None
    design = last.subproblem.point[0]
    lower, upper = last.lower_asymptote[0], last.upper_asymptote[0]
    rho = options.raa0 / 1.0  # The design width w is 1.
    approximated_violation = 1.0 + rho * (design - expansion_point) ** 2 * (upper - lower) / (
        (upper - design) * (design - lower)
    )
    # The curvature excess is about 1.2e-5, well above the subproblem accuracy of about 1e-10.
    assert last.subproblem.artificial_variables[0] == pytest.approx(
        approximated_violation, abs=1e-8
    )


def test_mma_subproblem_reaches_the_analytic_constrained_minimum() -> None:
    """A reciprocal inequality moves the MMA subproblem minimizer to its boundary."""

    subproblem = mma_subproblem(
        np.array([0.9]),
        np.array([[1.0], [0.0]]),
        np.array([[1.0], [1.0]]),
        np.array([0.0, -0.4]),
        np.array([-2.0]),
        np.array([2.0]),
        np.array([-1.0]),
        np.array([1.0]),
        options=MmaOptions(subproblem_tolerance=1e-12),
    )
    # f(x) = 1/(2-x) + 1/(x+2) increases for x > 0; 1/(x+2) - 0.4 <= 0 requires x >= 0.5.
    # The minimizer is x = 0.5 with f = 1/1.5 + 1/2.5 = 16/15. Its multiplier, about 1.78, is
    # below the artificial cost 1000, so the artificial variable is zero (exact penalty). The
    # interior-point solver with final barrier parameter 1e-12 meets both to 1e-9.
    assert subproblem.success
    assert subproblem.point[0] == pytest.approx(0.5, abs=1e-9)
    assert subproblem.artificial_variables[0] == pytest.approx(0.0, abs=1e-9)
    assert subproblem.objective_value == pytest.approx(16.0 / 15.0, abs=1e-9)


@pytest.mark.parametrize(("dimension", "rows"), [(3, 1), (2, 4)], ids=["m_below_n", "m_above_n"])
def test_mma_schur_newton_system_solves_the_same_subproblem(dimension: int, rows: int) -> None:
    """The Schur-complement and full Newton systems give the same MMA subproblem solution."""

    # The cases select the two eliminations: dx for m <= n and dlam for m > n.
    generator = np.random.default_rng(5)
    positive = generator.uniform(0.0, 1.0, size=(rows + 1, dimension))
    negative = generator.uniform(0.0, 1.0, size=(rows + 1, dimension))
    constants = np.concatenate(([0.0], -generator.uniform(0.6, 1.0, size=rows) * dimension))
    arguments = (
        np.full(dimension, 0.5),
        positive,
        negative,
        constants,
        np.full(dimension, -1.0),
        np.full(dimension, 2.0),
        np.zeros(dimension),
        np.ones(dimension),
    )
    full = mma_subproblem(*arguments, options=MmaOptions(newton_system="full"))
    schur = mma_subproblem(*arguments, options=MmaOptions(newton_system="schur"))
    assert full.success and schur.success
    np.testing.assert_allclose(schur.point, full.point, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(schur.multipliers, full.multipliers, rtol=1e-7, atol=1e-9)
    with pytest.raises(ValueError, match="newton_system"):
        MmaOptions(newton_system="lu")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("positive", "negative", "candidate", "error"),
    [
        ([[-1.0], [0.0]], [[1.0], [1.0]], None, "nonnegative"),
        ([[1.0], [0.0]], [[1.0], [-1.0]], None, "nonnegative"),
        ([[1.0], [0.0]], [[1.0], [1.0]], [0.5, 0.0, 0.0], "one finite design"),
        ([[1.0], [0.0]], [[1.0], [1.0]], [1.5, 0.0], "one finite design"),
    ],
    ids=["negative_positive_term", "negative_negative_term", "wrong_width", "outside_bounds"],
)
def test_mma_subproblem_rejects_malformed_inputs(
    positive: list[list[float]],
    negative: list[list[float]],
    candidate: list[float] | None,
    error: str,
) -> None:
    """The MMA subproblem rejects negative coefficients and malformed solver designs."""

    # A custom solver returns w = [x, y]; another length or x outside [-1, 1] is invalid.
    def run() -> MmaSubproblemResult:
        """Solve the case subproblem with its coefficients and optional injected design."""
        return mma_subproblem(
            np.array([0.9]),
            np.array(positive),
            np.array(negative),
            np.array([0.0, -0.4]),
            np.array([-2.0]),
            np.array([2.0]),
            np.array([-1.0]),
            np.array([1.0]),
            subproblem_solver=None
            if candidate is None
            else (lambda *arguments: (np.array(candidate), None)),
        )

    with pytest.raises(ValueError, match=error):
        run()


@pytest.mark.parametrize("lower_asymptote", [np.nan, -np.inf])
def test_mma_subproblem_rejects_a_nonfinite_asymptote(lower_asymptote: float) -> None:
    """The MMA subproblem rejects a NaN or infinite asymptote before it solves."""
    with pytest.raises(ValueError, match="asymptotes must contain only finite values"):
        mma_subproblem([0.0], [1.0], [1.0], [0.0], [lower_asymptote], [2.0], [-0.5], [1.0])


def test_mma_reported_subproblem_failure_stops_with_numerical_error() -> None:
    """A reported MMA subproblem failure gives NUMERICAL_ERROR at the last accepted design."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2,
        [[0.8]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.9),
    )
    result = method_of_moving_asymptotes(
        problem, subproblem_solver=lambda objective, start, bounds, constraint: (start, False)
    )
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success
    assert result.n_iterations == 0
    np.testing.assert_allclose(result.point, [0.8], atol=0.0)


def test_method_of_moving_asymptotes_reports_a_rounded_pole_collision() -> None:
    """MMA stops with NO_REPRESENTABLE_PROGRESS when an asymptote rounds onto the design."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0],
        [1e16],
        [1e16],
        [1e16 + 2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 2e16),
    )
    # Supplied derivatives, because no finite-difference probe is representable at this design.
    result = method_of_moving_asymptotes(
        problem,
        gradient_function=lambda scalar, point: np.array([1.0]),
        jacobian_function=lambda problem, point: (np.array([[1.0]]), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success
    assert result.n_iterations == 0


def test_sqp_line_search_reuses_the_start_merit_and_stays_inside_the_bounds() -> None:
    """The SQP merit search reuses the start value and evaluates rows only inside the box."""
    rows: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the rows and return (x - 2)**2."""
        rows.extend(points.copy())
        return (points[:, 0] - 2.0) ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 5.0),
    )
    result = sequential_quadratic_programming(
        problem, options=SqpOptions(max_iterations=1, use_bfgs=True)
    )
    # BFGS needs no Hessian probes, and the gradient and merit search reuse the start value.
    assert sum(float(row[0]) == 0.0 for row in rows) == 1
    assert all(0.0 <= float(row[0]) <= 1.0 for row in rows)
    assert 0.0 < result.point[0] <= 1.0


def test_sqp_observation_reuse_keeps_the_iterates_and_saves_rows() -> None:
    """SQP observation reuse keeps the iterates and needs fewer callback rows."""
    designs: dict[bool, list[bytes]] = {True: [], False: []}

    def make_problem(reuse: bool) -> OptimizationProblem:
        """Return the curved test problem whose objective records its rows under reuse."""

        def objective(points: FloatArray) -> FloatArray:
            """Record each row and return the squared distance to [2, 1]."""
            designs[reuse].extend(row.tobytes() for row in points + 0.0)
            return (points[:, 0] - 2.0) ** 2 + (points[:, 1] - 1.0) ** 2

        return OptimizationProblem.from_bounds(
            objective,
            [0.5, 0.0],
            [-2.0, -2.0],
            [2.0, 2.0],
            constraints=NonlinearConstraints(
                inequality=lambda points: np.sum(points**2, axis=1) - 1.0
            ),
        )

    # The curved inequality is active, so later iterations use the Lagrangian Hessian.
    reused = sequential_quadratic_programming(
        make_problem(True), options=SqpOptions(max_iterations=4)
    )
    fresh = sequential_quadratic_programming(
        make_problem(False), options=SqpOptions(max_iterations=4, reuse_observations=False)
    )
    assert reused.status is fresh.status
    assert_array_equal(reused.point, fresh.point)
    assert [record.objective_value for record in reused.history] == [
        record.objective_value for record in fresh.history
    ]
    assert set(designs[True]) == set(designs[False])
    assert reused.counts.objective < fresh.counts.objective
    assert reused.counts.constraints < fresh.counts.constraints


def test_default_penalty_inner_search_repeats_and_advances_one_generator() -> None:
    """Default penalty runs repeat, and successive inner searches draw new populations."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        [1.0, 1.0],
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(inequality=lambda points: 1.0 - np.sum(points, axis=1)),
    )
    options = PenaltyOptions(max_iterations=2)
    first = penalty_barrier(problem, options=options)
    second = penalty_barrier(problem, options=options)
    assert_array_equal(first.point, second.point)
    assert first.counts.objective == second.counts.objective
    assert first.initial_rng_state == second.initial_rng_state
    states = [record.inner_result.initial_rng_state for record in first.history]
    assert states[0] != states[1]


def test_batched_derivative_probes_keep_the_sqp_run_with_fewer_callback_calls() -> None:
    """Batched SQP derivative probes keep the run and rows with fewer callback calls."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.2, 0.3]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 + x[:, 1:] ** 2 - 2.0),
    )
    one_probe = sequential_quadratic_programming(problem)
    batched = sequential_quadratic_programming(
        problem,
        options=SqpOptions(derivative_policy=DerivativePolicy(evaluation_batch_size=None)),
    )
    assert one_probe.success and batched.success
    assert_array_equal(batched.point, one_probe.point)
    assert batched.n_iterations == one_probe.n_iterations
    assert batched.counts.objective == one_probe.counts.objective
    assert batched.counts.constraints == one_probe.counts.constraints
    assert batched.counts.objective_batches < one_probe.counts.objective_batches
    assert batched.counts.constraint_batches < one_probe.counts.constraint_batches


def test_sqp_armijo_merit_search_restores_feasibility_against_the_objective_slope() -> None:
    """The SQP Armijo search uses the merit slope and accepts a restoring step that raises f."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.0]],
        Bounds([-5.0], [5.0]),
        NonlinearConstraints(inequality=lambda x: 1.0 - x[:, :1]),
    )
    # d = 1 raises f (g @ d = 1), but weight 2 gives the merit slope 1 + 2 * (-1) = -1.
    result = sequential_quadratic_programming(
        problem, options=SqpOptions(line_search_options=BacktrackingOptions())
    )
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-8)
    first_search = result.history[0].line_search
    assert first_search is not None
    assert all(trial.search_type == "backtracking" for trial in first_search.iterations)


def test_two_point_derivatives_keep_the_slp_solution_with_fewer_rows() -> None:
    """Two-point SLP derivatives reach the same design with fewer callback rows."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.2, 0.3]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 + x[:, 1:] ** 2 - 2.0),
    )
    three_point = sequential_linear_programming(problem)
    two_point = sequential_linear_programming(
        problem,
        options=SlpOptions(
            derivative_policy=DerivativePolicy(
                first_derivative_stencil="two-point",
                gradient_step=TWO_POINT_GRADIENT_STEP,
                jacobian_step=TWO_POINT_GRADIENT_STEP,
            )
        ),
    )
    expected = np.array([1.0, 2.0]) * np.sqrt(2.0 / 5.0)
    assert three_point.success and two_point.success
    assert_allclose(two_point.point, expected, atol=1e-3)
    assert_allclose(two_point.point, three_point.point, atol=1e-6)
    assert two_point.counts.constraints < three_point.counts.constraints
    assert two_point.counts.objective < three_point.counts.objective


@pytest.mark.parametrize("method", ["slp", "sqp"])
def test_final_check_reuses_the_derivatives_of_an_unchanged_final_design(method: str) -> None:
    """The final check reuses the derivatives of an unchanged final design."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.5, 0.5]],
        Bounds([0.0, 0.0], [2.0, 2.0]),
        NonlinearConstraints(
            inequality=lambda x: x[:, :1] + x[:, 1:] - 2.0,
            equality=lambda x: x[:, :1] - x[:, 1:],
        ),
    )
    if method == "slp":
        reused = sequential_linear_programming(problem)
        fresh = sequential_linear_programming(
            problem, options=SlpOptions(reuse_final_derivatives=False)
        )
    else:
        reused = sequential_quadratic_programming(problem)
        fresh = sequential_quadratic_programming(
            problem, options=SqpOptions(reuse_final_derivatives=False)
        )
    assert reused.success and fresh.success
    assert_allclose(reused.point, [1.0, 1.0], atol=1e-6)
    assert_array_equal(reused.point, fresh.point)
    assert_array_equal(reused.history[-2].point, reused.point)
    # A fresh check repeats the central probes: 2 per variable for the objective and for
    # each constraint callback, and one more gradient evaluation.
    assert fresh.counts.objective - reused.counts.objective == 2 * 2
    assert fresh.counts.constraints - reused.counts.constraints == 2 * 2 * 2
    assert reused.counts.gradient is not None and fresh.counts.gradient is not None
    assert fresh.counts.gradient - reused.counts.gradient == 1


def test_augmented_lagrangian_reuses_the_inner_start_and_endpoint_observations() -> None:
    """Observation reuse saves the start and endpoint rows of each inner solve."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.2, 0.3]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 + x[:, 1:] ** 2 - 2.0),
    )
    reused = augmented_lagrangian(problem)
    fresh = augmented_lagrangian(
        problem, options=AugmentedLagrangianOptions(reuse_observations=False)
    )
    assert reused.success and fresh.success
    assert_array_equal(reused.point, fresh.point)
    assert reused.n_iterations == fresh.n_iterations
    # The memo answers the start and the endpoint of each inner solve: two rows each.
    saved = 2 * reused.n_iterations
    assert all(record.reused_rows == 2 for record in reused.history)
    assert all(record.reused_rows == 0 for record in fresh.history)
    assert fresh.counts.objective - reused.counts.objective == saved
    assert fresh.counts.constraints - reused.counts.constraints == saved


def test_augmented_lagrangian_observation_reuse_answers_an_empty_inner_request() -> None:
    """Observation reuse answers a zero-row inner request like the run without reuse."""
    empty_calls: list[str] = []

    def objective(x: FloatArray) -> FloatArray:
        """Return x0**2 + x1**2 per row and record an empty call."""
        if x.shape[0] == 0:
            empty_calls.append("objective")
        return x[:, 0] ** 2 + x[:, 1] ** 2

    problem = OptimizationProblem(
        objective,
        [[0.2, 0.3]],
        Bounds([-2.0, -2.0], [2.0, 2.0]),
        NonlinearConstraints(
            inequality=lambda x: x[:, :1] - 0.8,
            equality=lambda x: x[:, :1] + x[:, 1:] - 1.0,
        ),
    )
    answers: list[tuple[int, ...]] = []

    def inner(subproblem: OptimizationProblem) -> OptimizationResult:
        """Ask for zero rows, then run one quasi-Newton iteration."""
        answers.append(np.asarray(subproblem.objective(np.empty((0, 2)))).shape)
        return quasi_newton(subproblem, options=QuasiNewtonOptions(max_iterations=1))

    results = []
    for reuse in (True, False):
        empty_calls.clear()
        results.append(
            augmented_lagrangian(
                problem,
                inner_optimizer=inner,
                options=AugmentedLagrangianOptions(max_iterations=2, reuse_observations=reuse),
            )
        )
        if reuse:
            assert not empty_calls
    reused, fresh = results
    assert answers and all(shape == (0,) for shape in answers)
    assert reused.status is fresh.status
    assert_array_equal(reused.point, fresh.point)


@pytest.mark.parametrize(
    "formulation",
    [{"use_bfgs": True}, {"use_lagrangian_quadratic_formulation": False}],
)
def test_sqp_rejects_multiplier_seeds_that_no_hessian_reads(formulation: dict[str, bool]) -> None:
    """SQP rejects multiplier seeds with BFGS or without the Lagrangian Hessian, which skip them."""
    with pytest.raises(ValueError, match="initial_inequality_multipliers needs"):
        SqpOptions(initial_inequality_multipliers=1.0, **formulation)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initial_equality_multipliers needs"):
        SqpOptions(initial_equality_multipliers=1.0, **formulation)  # type: ignore[arg-type]
    assert SqpOptions(initial_inequality_multipliers=1.0).initial_inequality_multipliers == 1.0
