"""Check penalty, augmented Lagrangian, sequential, and moving-asymptote constrained methods.

Analytic equality and inequality problems give known constrained optima and multipliers.
Caller-supplied inner solvers exercise inaccurate, stopped, and invalid candidate outcomes.
Success requires feasibility and stationarity. Stationarity means no significant first-order
descent remains along feasible directions within the box.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import StationarityOptions
from designopt.point.differentiation import DerivativePolicy
from designopt.point.line_search import backtracking_search
from designopt.point.methods.augmented_lagrangian import (
    AugmentedLagrangianOptions,
    augmented_lagrangian,
)
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designopt.point.methods.method_of_moving_asymptotes import (
    MmaOptions,
    MmaSubproblemResult,
    method_of_moving_asymptotes,
    mma_subproblem,
)
from designopt.point.methods.penalty_barrier import (
    PenaltyOptions,
    penalty_barrier,
    penalty_factor_update,
)
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designopt.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designopt.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.options import LocalOptions
from designopt.point.problem import (
    Bounds,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import (
    EvaluationCounts,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
)


def _equality_problem() -> OptimizationProblem:
    """Return a one-variable problem whose constrained optimum is one."""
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
    """Create a controlled one-dimensional local or population problem."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return a one-dimensional problem with optimum at the active boundary x=1."""

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


def test_equality_solution_and_multiplier_match_analytic_optimum() -> None:
    """The equality optimum has objective one and multiplier two."""
    result = augmented_lagrangian(_equality_problem())
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=3e-6)
    assert_allclose(result.history[-1].equality_multipliers, [2.0], atol=1e-5)
    assert result.history[-1].stationarity <= 1e-5


def test_first_outer_step_records_penalty_used_and_multiplier_update() -> None:
    """For penalty two, the first unconstrained subproblem minimizes at 1.5.

    The stored penalty describes the solved subproblem. Its residual determines the next
    multiplier.
    """
    result = augmented_lagrangian(
        _equality_problem(),
        options=AugmentedLagrangianOptions(max_iterations=1, initial_penalty=2.0),
    )
    record = result.history[0]
    assert_allclose(record.starting_point, [0.0], atol=1e-12)
    assert_allclose(record.point, [1.5], atol=1e-5)
    assert_allclose(record.objective_value, 0.25, atol=1e-5)
    assert_allclose(record.starting_equality_multipliers, [0.0], atol=1e-12)
    assert_allclose(record.equality_multipliers, [1.0], atol=2e-5)
    assert_allclose(record.inner_result.objective_value, 0.5, atol=1e-5)
    assert not result.success
    with pytest.raises(ValueError):
        record.equality_multipliers[0] = 0.0


def test_subproblems_use_the_shifted_multiplier_objective() -> None:
    """Each inner objective matches the Powell-Hestenes-Rockafellar (PHR) formula.

    With penalty r, inequality multiplier m, and equality multiplier e, the inner objective adds
    (max(0, m + r*g)**2 - m**2) / (2*r) + e*h + r*h**2/2 to the base objective.
    The first inner result x = 0.25 updates m and e to 0 + 2 * 0.25 = 0.5 at penalty r = 2.
    At x = -2, m + r*g = -3.5 is negative, so the inactive inequality adds the constant -m**2/(2*r).
    """
    probes: list[FloatArray] = []

    def inner(subproblem: OptimizationProblem) -> OptimizationResult:
        """Probe the subproblem objective, then return a controlled candidate."""
        probes.append(np.asarray(subproblem.objective(np.array([[-2.0], [1.0]]))))
        target = 0.25 if len(probes) == 1 else 0.0
        start = replace(subproblem, initial_design=np.array([[target]]))
        return quasi_newton(start, options=LocalOptions(max_iterations=0))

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
    second = result.history[1]
    assert second.penalty == pytest.approx(2.0, abs=1e-12)
    assert_allclose(second.starting_inequality_multipliers, [0.5], atol=1e-12)
    assert_allclose(second.starting_equality_multipliers, [0.5], atol=1e-12)
    # Zero multipliers: x = -2 gives 0 + 2*4/2 = 4; x = 1 gives 2**2/4 + 2*1/2 = 2.
    assert_allclose(probes[0], [4.0, 2.0], atol=1e-12)
    # x = -2 gives -0.5**2/4 + 0.5*(-2) + 2*4/2 = 2.9375.
    # x = 1 gives (2.5**2 - 0.5**2)/4 + 0.5*1 + 2*1/2 = 3.
    assert_allclose(probes[1], [2.9375, 3.0], atol=1e-12)


def test_active_and_inactive_inequalities_have_correct_multipliers() -> None:
    """An upper bound at one is active, while a lower limit at minus one is inactive."""
    problem = replace(
        _equality_problem(),
        constraints=NonlinearConstraints(
            inequality=lambda points: np.column_stack((points[:, 0] - 1.0, -points[:, 0] - 1.0))
        ),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    assert_allclose(result.history[-1].inequality_multipliers, [2.0, 0.0], atol=1e-5)
    assert result.history[-1].complementarity <= 1e-6


def test_mixed_constraints_and_box_stationarity() -> None:
    """An equality fixes the first variable and a box bound limits the second."""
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
    assert_allclose(result.point, [0.5, 1.0], atol=1e-5)


def test_linear_and_nonlinear_constraints_are_both_enforced() -> None:
    """Combined constraint construction preserves each family's feasible set."""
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
    assert_allclose(result.objective_value, 3.25, atol=5e-6)


def test_inaccurate_inner_solver_cannot_claim_feasible_stagnation_as_success() -> None:
    """A feasible but nonstationary frozen inner iterate must not converge.

    Feasibility alone does not rule out significant first-order descent along feasible directions.
    """
    problem = replace(
        _equality_problem(),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 2.5),
    )
    result = augmented_lagrangian(
        problem,
        options=AugmentedLagrangianOptions(max_iterations=3),
        inner_optimizer=lambda subproblem: quasi_newton(
            subproblem, options=LocalOptions(max_iterations=0)
        ),
    )
    assert not result.success
    assert result.history[-1].constraint_violation <= 1e-12
    assert result.history[-1].stationarity > 1.0


def test_callback_and_sparse_history_keep_complete_outer_transitions() -> None:
    """Callbacks see every outer solve even when stored history is sparse."""
    observed = []

    def stop(record: object) -> bool:
        observed.append(record)
        return len(observed) == 4

    result = augmented_lagrangian(
        _equality_problem(),
        options=AugmentedLagrangianOptions(history_stride=3, stop_callback=stop),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 4
    assert result.history[-1].iteration == 4
    assert_allclose(result.history[-1].starting_point, observed[-2].point, atol=1e-12)


def test_accounting_includes_inner_solves_and_stationarity_probes() -> None:
    """Reported callback rows equal independent counts at the user-model boundary."""
    counts = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        counts["objective"] += points.shape[0]
        return (points[:, 0] - 2.0) ** 2

    def equality(points: np.ndarray) -> np.ndarray:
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
        ("feasibility_tolerance", -1.0),
        ("history_stride", 0),
    ],
)
def test_augmented_lagrangian_rejects_invalid_controls(name: str, value: float) -> None:
    """Invalid controls fail before any user objective is evaluated."""
    with pytest.raises((ValueError, TypeError), match=name):
        AugmentedLagrangianOptions(**{name: value})


def test_zero_budget_preserves_initial_point_without_outer_history() -> None:
    """A zero outer budget returns the original objective and initial feasibility."""
    result = augmented_lagrangian(
        _equality_problem(), options=AugmentedLagrangianOptions(max_iterations=0)
    )
    assert not result.success
    assert not result.history
    assert_allclose(result.point, [0.0], atol=1e-12)
    assert_allclose(result.objective_value, 4.0, atol=1e-12)


@pytest.mark.parametrize("status", [OptimizationStatus.STOPPED, OptimizationStatus.NUMERICAL_ERROR])
def test_explicit_inner_termination_propagates_to_outer_result(status: OptimizationStatus) -> None:
    """A stopped or numerically failed inner solve cannot become outer success."""

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Represent a caller-supplied solver terminating with the requested status."""
        return replace(quasi_newton(problem, options=LocalOptions(max_iterations=0)), status=status)

    result = augmented_lagrangian(_equality_problem(), inner_optimizer=inner)
    assert result.status is status
    assert not result.success
    assert result.n_iterations == 1


@pytest.mark.parametrize("candidate", [np.array([4.0]), np.array([np.nan]), np.array([1.0, 2.0])])
def test_invalid_inner_candidate_is_rejected(candidate: np.ndarray) -> None:
    """The outer solver validates caller-supplied points instead of trusting solver metadata."""

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Return a solver candidate that the outer solver must validate."""
        return replace(
            quasi_newton(problem, options=LocalOptions(max_iterations=0)), point=candidate
        )

    with pytest.raises(ValueError, match="inner_optimizer"):
        augmented_lagrangian(_equality_problem(), inner_optimizer=inner)


@pytest.mark.parametrize("fixed_point,success", [(1.0, True), (0.0, False)])
def test_all_fixed_box_requires_constraint_feasibility(fixed_point: float, success: bool) -> None:
    """Fixed variables allow no box-feasible movement, but their constraint residuals must still be
    feasible.
    """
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
    """Unavailable solver derivative accounting cannot become a measured zero.

    Unknown work inside the supplied function is reported as unavailable, not as a measured zero
    count.
    """
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return a finite stopped incumbent (best candidate so far) with unavailable derivative
        counts.
        """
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


def test_penalty_controller_composes_with_base_optimizer() -> None:
    """Penalty/barrier works with different solvers that follow the common result rules."""

    def base_optimizer(problem: OptimizationProblem) -> OptimizationResult:
        return quasi_newton(
            problem,
            options=LocalOptions(max_iterations=10, objective_tolerance=1e-8),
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
    """Omitting the inner optimizer still improves toward the constrained optimum."""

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
        OptimizationStatus.NO_FEASIBLE_STEP,
    )
    assert result.success == (
        result.status is OptimizationStatus.CONVERGED
        and bool(result.final_constraints.feasible(result.problem.constraint_tolerance)[0])
    )
    if result.status is OptimizationStatus.MAX_ITERATIONS:
        assert result.n_iterations == 3


def test_penalty_factor_update_has_the_analytic_value() -> None:
    """Controlled penalty coefficients produce the documented update."""

    assert penalty_factor_update(10.0, 5.0, 4) == pytest.approx(2.5, abs=1e-12)


def test_stationarity_check_keeps_the_stricter_tolerance_of_combined_sources() -> None:
    """A loose nonlinear source cannot certify a design that a strict linear row rejects.

    Minimize x on [-1, 1] subject to the linear row -x <= 0 (tolerance 1e-8) and the inactive
    nonlinear row x - 0.5 <= 0 (tolerance 1e-2). The minimum is x = 0. The base optimizer keeps
    the start x = 1e-4, so the penalty method claims convergence after one unchanged step.
    The linear row is 1e-4 inside its bound, which is far outside its own tolerance 1e-8, so it
    is not active, and the direction toward x = 0 still decreases the objective. The final
    first-order check must therefore reject the claim.
    """

    def keep_start(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return the start of the subproblem as its result."""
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
        linear_constraints=LinearConstraints(1, [[-1.0]], [0.0], tolerance=1e-8),
    )
    result = penalty_barrier(
        problem, base_optimizer=keep_start, options=PenaltyOptions(max_iterations=2)
    )
    np.testing.assert_allclose(result.point, [1e-4], atol=0.0)
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


def test_penalty_preserves_inner_stop_and_scalarizes_vectors_per_row() -> None:
    """A stopped scalar or batched inner solver yields the same scalarized merit."""
    problem = _bounded_problem(
        lambda points: np.column_stack((points[:, 0], 2 * points[:, 0])),
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Verify a literal multiresponse sum and return a user-requested stop."""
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
    """A solver without the declared barrier capability fails before random trials."""

    def objective(points: np.ndarray) -> np.ndarray:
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
    """A declared partial of differential evolution keeps a feasible seed beside rejected rows.

    With zero inner generations, comparison alone must reject infinite transformed objectives.
    """
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda points: -points[:, :1]),
    )
    inner = partial(
        differential_evolution,
        options=DifferentialEvolutionOptions(population_size=3, max_iterations=0),
        sampling_function=lambda problem, count, generator, options: np.full((count, 1), -0.5),
    )
    inner.supports_infinite_objective = True  # type: ignore[attr-defined]
    result = penalty_barrier(
        problem,
        base_optimizer=inner,
        barrier=True,
        options=PenaltyOptions(max_iterations=2, stationarity=StationarityOptions(verify=False)),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value == pytest.approx(0.25, abs=1e-12)
    assert bool(result.final_constraints.feasible()[0])
    assert np.any(np.isposinf(result.history[0].inner_result.initial_population_objectives))
    assert np.isfinite(result.history[0].inner_result.objective_value)


def test_default_barrier_solver_accepts_a_feasible_fixed_design() -> None:
    """The default solver supports a barrier problem without extra capability configuration.

    Fixed bounds leave only x=0.5, so the original objective is exactly its square.
    """
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([0.5], [0.5]),
        NonlinearConstraints(inequality=lambda points: -points[:, :1]),
    )
    result = penalty_barrier(
        problem,
        barrier=True,
        options=PenaltyOptions(max_iterations=1, stationarity=StationarityOptions(verify=False)),
    )
    assert result.objective_value == pytest.approx(0.25, abs=1e-12)
    assert bool(result.final_constraints.feasible()[0])


def test_slp_sqp_and_mma_make_feasible_progress() -> None:
    """All constrained solvers approach the active-boundary solution."""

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


def test_slp_linear_step_on_a_variable_bound_keeps_converging() -> None:
    """The optimum is the projection of (1, 2) onto x + y = 1: point (0, 1), objective 2.

    The second linear subproblem returns a step that HiGHS places on a variable
    bound within roundoff.
    """

    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.0, 0.0]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(inequality=lambda x: (x[:, 0] + x[:, 1] - 1.0).reshape(-1, 1)),
    )
    result = sequential_linear_programming(problem, options=SlpOptions(max_iterations=5))
    assert result.status == OptimizationStatus.CONVERGED
    assert_allclose(result.point, [0.0, 1.0], atol=1e-9)
    assert result.objective_value == pytest.approx(2.0, abs=5e-10)
    assert result.final_constraints.feasible(1e-9).tolist() == [True]


def test_slp_move_limit_function_overrides_built_in_selection() -> None:
    """An explicit move-limit callback controls the step interval."""

    def custom_move_limit(
        point: object,
        move_limit: object,
        lower: object,
        upper: object,
    ) -> Bounds:
        """Restrict this single step to a small interval distinct from the default."""
        return Bounds([0.25], [0.30])

    result = sequential_linear_programming(
        _active_boundary_problem(),
        options=SlpOptions(max_iterations=1, tolerance=2e-4, move_limit=0.5),
        move_limit_function=custom_move_limit,
    )
    assert_allclose(result.point, [0.30], atol=1e-9)
    assert result.final_constraints.feasible()[0]


def test_slp_impossible_problem_reports_no_feasible_step() -> None:
    """An infeasible linearized subproblem reports the project status for unavailable feasible
    steps.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1))),
    )
    result = sequential_linear_programming(
        problem,
        options=SlpOptions(
            max_iterations=1,
            max_feasibility_retries=2,
            line_search=False,
        ),
    )
    assert result.status == OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


@pytest.mark.parametrize(
    "solver",
    [sequential_quadratic_programming, method_of_moving_asymptotes, sequential_linear_programming],
)
def test_constrained_local_objective_probes_call_no_constraint_callback(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Objective-only probes leave fewer constraint rows than objective rows.

    The analytic optimum of (x - 1)**2 subject to x <= 0.5 is x = 0.5 with objective 0.25.
    The objective slope there is 1. The default objective-change tolerance 1e-6 therefore
    matches a design and objective tolerance of 1e-6.
    The analytic Jacobian removes constraint finite differences. Constraint rows then come only
    from iterates, merit trials, and final checks. Objective gradient probes add objective rows.
    An evaluator that also called the constraints at each objective probe would make the
    constraint count at least the objective count.
    """
    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [[0.0]],
        Bounds([-2.0], [2.0]),
        NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    result = solver(problem, jacobian_function=lambda _, point: (np.ones((1, 1)), np.empty((0, 1))))
    assert result.success
    np.testing.assert_allclose(result.point, [0.5], atol=1e-6)
    assert result.objective_value == pytest.approx(0.25, abs=1e-6)
    assert result.counts.constraints < result.counts.objective


def test_numerical_constraint_jacobian_evaluates_each_probe_design_once() -> None:
    """A numerical Jacobian adds 2 probe designs per variable, each calling both callbacks once.

    The minimum of (x0 - 1)**2 + (x1 - 2)**2 subject to x0 + x1 <= 2 and x0 = x1 is (1, 1).
    The constraints are linear, so one SLP step without line search reaches it with either
    Jacobian. Both runs then evaluate the same designs, apart from the stencil probes.
    The interior start (0.5, 0.5) gives central stencils with 2 probes per variable.
    With 2 variables and 2 callbacks, the numerical route adds 2 * 2 * 2 = 8 constraint rows.
    """
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.5, 0.5]],
        Bounds([0.0, 0.0], [2.0, 2.0]),
        NonlinearConstraints(
            inequality=lambda x: x[:, :1] + x[:, 1:] - 2.0,
            equality=lambda x: x[:, :1] - x[:, 1:],
        ),
    )
    one_step = SlpOptions(max_iterations=1, line_search=False)
    numerical = sequential_linear_programming(problem, options=one_step)
    analytic = sequential_linear_programming(
        problem,
        options=one_step,
        jacobian_function=lambda _, point: (np.array([[1.0, 1.0]]), np.array([[1.0, -1.0]])),
    )
    for result in (numerical, analytic):
        np.testing.assert_allclose(result.point, [1.0, 1.0], atol=1e-6)
        assert result.feasible
    assert numerical.counts.constraints - analytic.counts.constraints == 2 * 2 * 2


def test_constrained_stationarity_uses_scalarized_vector_objective() -> None:
    """Opposing objective columns are checked using the same sum as the solve."""
    problem = OptimizationProblem(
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
    """Analytic providers remain authoritative during convergence verification."""
    constraints = NonlinearConstraints(inequality=lambda points: points[:, 0] - 1)
    problem = _bounded_problem(lambda points: points[:, 0], constraints)
    result = sequential_linear_programming(
        problem,
        options=SlpOptions(
            max_iterations=1,
            line_search=False,
            derivative_policy=DerivativePolicy(gradient_relative_step=1e-3),
        ),
        convergence_function=lambda *args: True,
        gradient_function=lambda objective, point: np.zeros(1),
        jacobian_function=lambda problem, point: (np.ones((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success


def test_native_constrained_zero_iterations_preserve_an_honest_budget_result() -> None:
    """A zero outer budget evaluates the initial design without claiming first-order optimality.

    Evaluating a design alone cannot establish optimality without a stationarity check.
    """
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
    """Negative objective curvature produces a real step and a valid first-order optimum."""
    problem = OptimizationProblem(
        lambda x: -(x[:, 0] ** 2),
        [[0.5]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), -1.0)),
    )
    result = sequential_quadratic_programming(problem, options=SqpOptions(max_iterations=5))
    assert result.success
    assert result.feasible
    assert result.objective_value == pytest.approx(-1.0, abs=1e-6)
    assert abs(result.point[0]) == pytest.approx(1.0, abs=1e-6)


def test_sqp_backtracking_restores_a_linear_equality_with_default_subsolver() -> None:
    """Strict merit weights give an infeasible linear start a useful restoring step."""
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
    """Callbacks that overwrite one output array give the same BFGS iterates as fresh arrays."""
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
        """Run two short BFGS iterations; return the retained designs."""
        gradient_buffer = np.zeros(2)
        jacobian_buffer = np.zeros((1, 2))

        def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
            """Return the exact objective gradient (x, 4 y)."""
            gradient_buffer[:] = [point[0], 4.0 * point[1]]
            return gradient_buffer if reuse else gradient_buffer.copy()

        def jacobian(
            problem: OptimizationProblem, point: FloatArray
        ) -> tuple[FloatArray, FloatArray]:
            """Return no inequality rows and the equality Jacobian row (2 x, 1)."""
            jacobian_buffer[:] = [[2.0 * point[0], 1.0]]
            return np.empty((0, 2)), jacobian_buffer if reuse else jacobian_buffer.copy()

        def tenth_step(
            merit: Callable[[FloatArray], float],
            point: FloatArray,
            direction: FloatArray,
            maximum: float,
        ) -> LineSearchResult:
            """Accept a fixed short step, so the second step depends on the BFGS update."""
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
    """A failed nonlinear step reports no feasible step, not a certified infeasible model."""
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
    """The real reciprocal solver reaches an analytic feasible constrained minimum."""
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
    np.testing.assert_allclose(result.point, [0.2, 0.6], atol=3e-3)
    assert np.sum(result.point) == pytest.approx(0.8, abs=1e-6)


def test_mma_fixed_coordinate_matches_the_free_problem_without_invalid_arithmetic() -> None:
    """An irrelevant fixed coordinate does not alter reciprocal optimization."""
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


def test_mma_all_fixed_coordinates_have_a_finite_stationary_result() -> None:
    """A fully fixed model is a legitimate bounded optimization problem."""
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


def test_mma_subproblem_reaches_the_analytic_constrained_minimum() -> None:
    """A reciprocal inequality moves the separable subproblem minimizer to its boundary."""

    subproblem = mma_subproblem(
        np.array([0.9]),
        np.array([[1.0], [0.0]]),
        np.array([[1.0], [1.0]]),
        np.array([0.0, -0.4]),
        np.array([-2.0]),
        np.array([2.0]),
        np.array([-1.0]),
        np.array([1.0]),
        options=MmaOptions(tolerance=1e-12),
    )
    # f(x) = 1/(2-x) + 1/(x+2) increases for x > 0; 1/(x+2) - 0.4 <= 0 requires x >= 0.5.
    # The minimizer is x = 0.5 with f = 1/1.5 + 1/2.5 = 16/15; SLSQP meets it to 1e-9.
    assert subproblem.success
    assert subproblem.point[0] == pytest.approx(0.5, abs=1e-9)
    assert subproblem.objective_value == pytest.approx(16.0 / 15.0, abs=1e-9)


@pytest.mark.parametrize(
    ("positive", "negative", "candidate", "error"),
    [
        ([[-1.0], [0.0]], [[1.0], [1.0]], None, "nonnegative"),
        ([[1.0], [0.0]], [[1.0], [-1.0]], None, "nonnegative"),
        ([[1.0], [0.0]], [[1.0], [1.0]], [0.5, 0.5], "one value per design variable"),
        ([[1.0], [0.0]], [[1.0], [1.0]], [1.5], None),
    ],
    ids=["negative_positive_term", "negative_negative_term", "wrong_width", "outside_bounds"],
)
def test_mma_subproblem_rejects_malformed_inputs(
    positive: list[list[float]],
    negative: list[list[float]],
    candidate: list[float] | None,
    error: str | None,
) -> None:
    """A negative coefficient makes a reciprocal term concave, so the subproblem is not convex.

    A candidate must have one coordinate per variable. A custom candidate outside the
    subproblem bounds [-1, 1] is not a solution: it reports success False and a NaN objective.
    """

    def run() -> MmaSubproblemResult:
        """Solve the analytic subproblem with the case coefficients and optional candidate."""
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
            else (lambda *arguments: np.array(candidate)),
        )

    if error is not None:
        with pytest.raises(ValueError, match=error):
            run()
        return
    outside = run()
    assert not outside.success
    assert np.isnan(outside.objective_value)
