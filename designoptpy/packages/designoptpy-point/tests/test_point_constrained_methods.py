# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check penalty, augmented Lagrangian, sequential, and moving-asymptote constrained methods.

Analytic equality and inequality problems give known constrained optima and multipliers.
Caller-supplied inner solvers exercise inaccurate, stopped, and invalid candidate outcomes.
Success requires feasibility and stationarity. Stationarity means no significant first-order
descent remains along feasible directions within the box.

Here, feasible means that the configured optimization constraints are satisfied.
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
from designoptpy.point.options import LocalOptions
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
    """Return a one-variable problem whose constrained optimum is one.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The equality x = 1 fixes the feasible design of (x - 2)**2 on [-3, 3], started
    at zero. The objective is one there, with equality multiplier two.
    """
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
    """Create a controlled one-dimensional local or population problem.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray] | None
        Objective callback evaluated on design rows; None selects the fixture's sum-
        of-squares default.
    constraints : NonlinearConstraints | None
        Optional nonlinear residual callbacks. None creates no nonlinear
        requirements.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The domain is [-2, 2] with initial design zero. The default objective x**2 has
    its zero minimum there; supplied callbacks replace the objective or add
    nonlinear requirements.
    """
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return a one-dimensional problem with optimum at the active boundary x=1.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The domain is [0, 3], started at 0.25, with inequality x <= 1. The unconstrained
    minimum two projects to constrained optimum one with objective one.
    """

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


def test_equality_solution_and_multiplier_match_analytic_optimum() -> None:
    """The equality optimum has objective one and multiplier two.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective gradient at the start x = 0 is -4, so the stationarity threshold
    is the tolerance 1e-5 times max(1, 4).

    Regression: Prevent lost equality multipliers or incorrect stationarity scaling.
    """
    result = augmented_lagrangian(_equality_problem())
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=3e-6)
    assert_allclose(result.history[-1].equality_multipliers, [2.0], atol=1e-5)
    assert result.history[-1].stationarity_threshold == pytest.approx(4e-5, rel=1e-6)
    assert result.history[-1].stationarity <= result.history[-1].stationarity_threshold


def test_augmented_lagrangian_accepts_outward_infinite_bounds() -> None:
    """An unbounded box is a valid augmented-Lagrangian problem.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimize (x - 2)**2 subject to x = 1 on (-inf, inf). The default inner quasi-
    Newton solver accepts the unbounded box, and the run converges to the
    constrained optimum x = 1.

    Regression: Prevent infinite bounds from blocking augmented-Lagrangian equality solves.
    """
    problem = replace(_equality_problem(), bounds=Bounds([-np.inf], [np.inf]))
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)


def test_augmented_lagrangian_result_reports_final_multipliers_without_history() -> None:
    """The result keeps the final multipliers and KKT residuals also without retained records.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For ``min (x - 2)**2`` subject to ``x - 1 = 0``, stationarity ``2 (x - 2) + nu = 0`` at
    x = 1 gives the equality multiplier ``nu = 2``. The problem has no inequality, so the
    complementarity is zero. With ``history_limit=0`` the same final fields come from the run,
    not from a record. With ``max_iterations=0`` no outer iteration completes: the multipliers
    are the zero starting values and the KKT residuals are unavailable.

    Regression: final optimality evidence disappears with thinned history.
    """
    result = augmented_lagrangian(_equality_problem())
    assert result.status is OptimizationStatus.CONVERGED
    assert result.equality_multipliers is not None and result.inequality_multipliers is not None
    assert result.stationarity is not None and result.stationarity_threshold is not None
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
    assert_array_equal(unstarted.equality_multipliers, [0.0])
    assert unstarted.inequality_multipliers.shape == (0,)
    assert unstarted.stationarity is None
    assert unstarted.stationarity_threshold is None
    assert unstarted.complementarity is None


def test_augmented_lagrangian_narrow_box_does_not_certify_a_nonstationary_design() -> None:
    """A box narrower than the tolerance cannot hide a large Lagrangian gradient.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimize -x on [0, 1e-8] with the inactive inequality -1 <= 0. The inner solver
    returns its start x = 0, where the gradient -1 points into the box. The mapping
    x - clip(x - g) is only the box width 1e-8 there, below the tolerance. The
    projected gradient keeps gradient units: its norm is one, so the run must not
    report convergence.

    Regression: Prevent narrow boxes from hiding nonzero Lagrangian gradients.
    """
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
            subproblem, options=LocalOptions(max_iterations=0)
        ),
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert result.history[-1].stationarity == pytest.approx(1.0, rel=1e-6)
    assert result.history[-1].stationarity_threshold == pytest.approx(1e-5, rel=1e-6)


def test_first_outer_step_records_penalty_used_and_multiplier_update() -> None:
    """For penalty two, the first unconstrained subproblem minimizes at 1.5.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The stored penalty describes the solved subproblem. Its residual determines the
    next multiplier.

    Regression: Prevent confusion between the solved penalty and updated multipliers.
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

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Let r be the penalty, m the inequality multiplier, and e the equality multiplier.
    The inner objective adds (max(0, m + r*g)**2 - m**2) / (2*r) + e*h + r*h**2/2 to
    the base objective. The first inner result x = 0.25 updates m and e to 0 + 2 * 0.25 = 0.5
    at penalty r = 2. At x = -2, m + r*g = -3.5 is negative, so the inactive
    inequality adds the constant -m**2/(2*r).

    Regression: Prevent shifted inequality models from losing inactive constant terms.
    """
    probes: list[FloatArray] = []

    def inner(subproblem: OptimizationProblem) -> OptimizationResult:
        """Probe the subproblem objective, then return a controlled candidate.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Transformed scalar problem supplied by the outer constrained solver.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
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
    """An upper bound at one is active, while a lower limit at minus one is inactive.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At x = 1, the objective gradient is -2. The active upper inequality needs
    multiplier two, while the lower inequality is slack and has multiplier zero.

    Regression: Prevent nonzero inactive multipliers or lost complementarity.
    """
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
    """An equality fixes the first variable and a box bound limits the second.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The equality fixes x0 = 0.5. The second objective coordinate wants three but is
    capped at one, giving the joint optimum (0.5, 1).

    Regression: Prevent equality and active box constraints from losing their combined optimum.
    """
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
    """Combined constraint construction preserves each family's feasible set.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The linear equality fixes x0 = 1 and the nonlinear inequality caps x1 at 0.5.
    Squared distance to (2, 2) is then 1 + 2.25 = 3.25.

    Regression: Prevent merged linear/nonlinear constraints from losing either restriction.
    """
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

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Feasibility alone does not rule out significant first-order descent along
    feasible directions.

    Regression: Prevent a frozen feasible inner design from being certified without stationarity.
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
    """Callbacks see every outer solve even when stored history is sparse.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The callback stops after four complete outer solves. Sparse history must still
    keep the fourth transition and its origin at the third accepted point.

    Regression: Prevent sparse retention from losing callback transitions or their origins.
    """
    observed = []

    def stop(record: AugmentedLagrangianIteration) -> bool:
        """Record every outer transition and request termination at the fourth one.

        Parameters
        ----------
        record : AugmentedLagrangianIteration
            Completed outer iteration or solver record appended to the captured
            observation list.

        Returns
        -------
        bool
            True only when the fourth outer transition has been appended; False on the
            earlier transitions.

        Notes
        -----
        The literal output is ``len(observed) == 4``.
        """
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
    """Reported callback rows equal independent counts at the user-model boundary.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Outer work includes transformed inner solves and separate final stationarity
    probes. Independent user counters measure both without relying on nested result
    totals.

    Regression: Prevent outer counts from omitting inner-solve or stationarity-probe work.
    """
    counts = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows while evaluating (x - 2)**2.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 2.0) ** 2``, with one output row per input
            design.

        Notes
        -----
        The objective gradient at the start is -4. Independent row totals include inner
        optimization and outer stationarity probes.
        """
        counts["objective"] += points.shape[0]
        return (points[:, 0] - 2.0) ** 2

    def equality(points: FloatArray) -> FloatArray:
        """Count equality rows while evaluating x - 1.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] - 1.0``, with one output row per input
            design.

        Notes
        -----
        The equality residual vanishes at x = 1, fixing objective value one. Counting
        this separate callback exposes missing constraint work.
        """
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
    """Invalid controls fail before any user objective is evaluated.

    Parameters
    ----------
    name : str
        Selected registry name or option field; the parameter table defines the
        exercised cases. Cases: ``'initial_penalty'``, ``'penalty_growth'``,
        ``'required_progress'``, ``'maximum_penalty'``, ``'gradient_step'``,
        ``'constraint_tolerance'``, ``'history_stride'``.
    value : float
        Deliberately invalid control from the parameter table, rather than a
        supported numerical input. Cases: ``0.0``, ``1.0``, ``float('nan')``,
        ``-1.0``, ``0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Penalty factors and growth, progress fractions, derivative steps, tolerances,
    and history strides each have distinct valid domains. The selected invalid field
    must be named in its error.

    Regression: Prevent invalid penalty, tolerance, or retention controls from being accepted.
    """
    with pytest.raises((ValueError, TypeError), match=name):
        AugmentedLagrangianOptions(**{name: value})


def test_zero_budget_preserves_initial_point_without_outer_history() -> None:
    """A zero outer budget returns the original objective and initial feasibility.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    No outer subproblem is solved at a zero cap. The initial equality-problem design
    zero retains original objective four and an empty outer history.

    Regression: Prevent zero outer iterations from losing start costs or inventing history.
    """
    result = augmented_lagrangian(
        _equality_problem(), options=AugmentedLagrangianOptions(max_iterations=0)
    )
    assert not result.success
    assert not result.history
    assert_allclose(result.point, [0.0], atol=1e-12)
    assert_allclose(result.objective_value, 4.0, atol=1e-12)


@pytest.mark.parametrize("status", [OptimizationStatus.STOPPED, OptimizationStatus.NUMERICAL_ERROR])
def test_explicit_inner_termination_propagates_to_outer_result(status: OptimizationStatus) -> None:
    """A stopped or numerically failed inner solve cannot become outer success.

    Parameters
    ----------
    status : OptimizationStatus
        Expected or injected termination status for the selected controlled case.
        Cases: ``OptimizationStatus.STOPPED``,
        ``OptimizationStatus.NUMERICAL_ERROR``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    STOPPED and NUMERICAL_ERROR describe an explicit inner termination. The outer
    result must preserve that cause instead of declaring convergence.

    Regression: Prevent explicit inner stop or numerical failure from becoming outer success.
    """

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Represent a caller-supplied solver terminating with the requested status.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
        return replace(quasi_newton(problem, options=LocalOptions(max_iterations=0)), status=status)

    result = augmented_lagrangian(_equality_problem(), inner_optimizer=inner)
    assert result.status is status
    assert not result.success
    assert result.n_iterations == 1


@pytest.mark.parametrize("candidate", [np.array([4.0]), np.array([np.nan]), np.array([1.0, 2.0])])
def test_invalid_inner_candidate_is_rejected(candidate: FloatArray) -> None:
    """The outer solver validates caller-supplied points instead of trusting solver
    metadata.

    Parameters
    ----------
    candidate : FloatArray
        Injected inner design or combined design/artificial vector, intentionally
        malformed in the selected case. Cases: ``np.array([4.0])``,
        ``np.array([np.nan])``, ``np.array([1.0, 2.0])``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    An inner solver's result metadata cannot validate its coordinates. The outer
    problem still requires finite values, matching dimension, and membership in [-3,
    3].

    Regression: Prevent nonfinite, out-of-box, or wrong-width inner candidates from being trusted.
    """

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Return a solver candidate that the outer solver must validate.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
        return replace(
            quasi_newton(problem, options=LocalOptions(max_iterations=0)), point=candidate
        )

    with pytest.raises(ValueError, match="inner_optimizer"):
        augmented_lagrangian(_equality_problem(), inner_optimizer=inner)


@pytest.mark.parametrize("fixed_point,success", [(1.0, True), (0.0, False)])
def test_all_fixed_box_requires_constraint_feasibility(fixed_point: float, success: bool) -> None:
    """Fixed variables allow no box-feasible movement, but their constraint residuals
    must still be feasible.

    Parameters
    ----------
    fixed_point : float
        Sole permitted coordinate, one for the feasible equality or zero for its
        violated counterpart. Cases: ``1.0``, ``0.0``.
    success : bool
        Expected success flag after evaluating the sole permitted design's equality
        residual. Cases: ``True``, ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A singleton box has no feasible direction, but equality x = 1 still applies.
    Only the fixed design one can satisfy both requirements.

    Regression: Prevent fixed bounds from certifying a design that violates its equality constraint.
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

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``penalty_barrier``, ``augmented_lagrangian``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Unknown work inside the supplied function is reported as unavailable, not as a
    measured zero count.

    Regression: Prevent unavailable inner derivative counts from becoming measured zero work.
    """
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return a finite stopped incumbent (best candidate so far) with unavailable
        derivative counts.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Transformed scalar problem supplied by the outer constrained solver.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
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


def test_penalty_stop_request_takes_priority_over_a_failed_inner_solve() -> None:
    """An outer stop request decides the status of its completed outer iteration.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The inner solve reports NUMERICAL_ERROR, and the outer stop callback returns
    True for the same outer record. The run stops with STOPPED, as the augmented
    Lagrangian method does. The stop rule applies before the failure rule.

    Regression: Prevent an inner numerical failure from overriding an explicit outer stop request.
    """
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )

    def failed(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return a finite design with a reported numerical failure.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Transformed scalar problem supplied by the outer constrained solver.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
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
    """Penalty/barrier works with different solvers that follow the common result
    rules.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent custom base solvers from losing raw costs or constrained progress.
    """

    def base_optimizer(problem: OptimizationProblem) -> OptimizationResult:
        """Solve a penalty subproblem with at most ten quasi-Newton iterations.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        This fixture runs a real quasi-Newton inner solve with objective tolerance 1e-8.
        The outer controller owns penalty updates and final constraint qualification.
        """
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
    """Omitting the inner optimizer still improves toward the constrained optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent default inner solves from losing progress or misreporting success.
    """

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
    """Controlled penalty coefficients produce the documented update.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The documented schedule maps initial factor ten and current factor five at
    iteration four to 2.5. This literal case fixes the update's coefficient
    convention.

    Regression: Prevent the penalty-factor schedule from returning the wrong analytic coefficient.
    """

    assert penalty_factor_update(10.0, 5.0, 4) == pytest.approx(2.5, abs=1e-12)


@pytest.mark.parametrize("barrier", [False, True])
def test_penalty_equality_function_replaces_the_squared_equality_penalty(barrier: bool) -> None:
    """A custom equality penalty changes the subproblem of both penalty and barrier mode.

    Parameters
    ----------
    barrier : bool
        True runs barrier mode, False penalty mode.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem minimizes ``(x - 2)**2`` subject to ``x - 1 = 0`` from ``x = 0`` with factor
    ``0.5`` and one outer iteration. With ``P_e(h) = h**4`` the subproblem
    ``(x - 2)**2 + 2 (x - 1)**4`` has its minimum at ``x = 1.5`` with value ``0.375``. The
    default ``h**2`` gives ``(x - 2)**2 + 2 (x - 1)**2``, minimum ``x = 4/3``, value ``2/3``.
    The problem has no inequality, so barrier mode builds the same subproblem. Barrier mode
    needs a base optimizer that declares ``supports_infinite_objective``, so the test marks a
    ``functools.partial`` wrapper of quasi-Newton.

    Regression: the equality penalty stays squared when a custom function is supplied.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(equality=lambda x: x[:, :1] - 1.0),
    )
    base_optimizer = partial(quasi_newton)
    base_optimizer.supports_infinite_objective = True  # type: ignore[attr-defined]
    cases = (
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
    """A loose nonlinear source cannot certify a design that a strict linear row
    rejects.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem minimizes x on [-1, 1] subject to the linear row -x <= 0 (tolerance
    1e-8) and the inactive nonlinear row x - 0.5 <= 0 (tolerance 1e-2). The minimum
    is x = 0. The base optimizer keeps the start x = 1e-4. The penalty method then
    claims convergence at the second, unchanged subproblem result. The first
    comparison uses an infinite previous objective.

    The linear row is 1e-4 inside its bound. This distance is far larger than its own
    tolerance 1e-8, so the row is not active. The direction toward x = 0 still
    decreases the objective. The final first-order check must therefore reject the
    claim with STALLED: the stop rule fired, but the design is not stationary.

    Regression: Prevent loose nonlinear tolerances from activating stricter linear rows early.
    """

    def keep_start(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return the start of the subproblem as its result.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Transformed scalar problem supplied by the outer constrained solver.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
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
    assert result.status is OptimizationStatus.STALLED
    assert not result.success


def _keep_start(subproblem: OptimizationProblem) -> OptimizationResult:
    """Return the start of a penalty subproblem as its result (a frozen inner solver).

    Parameters
    ----------
    subproblem : OptimizationProblem
        Transformed scalar problem supplied by the outer constrained solver.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    The fixture controls the returned evidence explicitly. Its status is test input
    and does not certify an independent production solve.
    """
    return sampling_optimization(
        subproblem, options=SamplingOptions(points=subproblem.initial_design)
    )


_keep_start.supports_infinite_objective = True  # type: ignore[attr-defined]


def test_stationarity_simplex_controls_reach_the_verification_lp() -> None:
    """The simplex controls of StationarityOptions set the pivot budget of the check LP.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective ``6e-7 * (x0 + x1)`` at the interior design (0, 0) has the gradient
    infinity norm 6e-7, below the tolerance 1e-6, so the check passes. Its LP still needs
    pivots to reach the direction of steepest descent, because the reduced costs ``-6e-7``
    are material relative to the largest reduced cost. A pivot budget of zero therefore ends
    the LP before an optimum, and the claim becomes STALLED. Invalid controls raise before
    any solve.

    Regression: Prevent the stationarity LP from ignoring the simplex controls of its options,
    or from accepting an invalid pivot budget or pivot rule.
    """
    problem = OptimizationProblem(
        lambda x: 6e-7 * (x[:, 0] + x[:, 1]),
        [[0.0, 0.0]],
        Bounds([-1.0, -1.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda x: np.full((len(x), 1), -1.0)),
    )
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
    """The final check minimizes g @ d over norm(d, 1) <= 1, without truncation at
    inactive bounds.

    Parameters
    ----------
    design : list[float]
        Finite initial design vector, or one scalar line-search design inside the
        declared interval. Cases: ``[2.5e-09]``, ``[0.0, 0.0]``.
    objective : Callable[[FloatArray], FloatArray]
        Objective callback evaluated on design rows; None selects the fixture's sum-
        of-squares default. Cases: ``lambda x: -x[:, 0]``, ``lambda x: 6e-07 * (x[:,
        0] + x[:, 1])``.
    lower : list[float]
        Coordinate lower bounds. Outward negative infinity denotes an absent lower
        face. Cases: ``[0.0]``, ``[-1.0, -1.0]``.
    upper : list[float]
        Coordinate upper bounds. Outward positive infinity denotes an absent upper
        face. Cases: ``[1e-08]``, ``[1.0, 1.0]``.
    status : OptimizationStatus
        Expected or injected termination status for the selected controlled case.
        Cases: ``OptimizationStatus.STALLED``, ``OptimizationStatus.CONVERGED``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both cases use the gradient-method tolerance 1e-6. In the box [0, 1e-8], -x has
    gradient -1 at the interior design 2.5e-9. A unit direction still descends,
    although the box is narrower than the tolerance, so the claim is STALLED.

    The gradient (6e-7, 6e-7) has the infinity norm 6e-7. This is below
    1e-6 * max(1, ||pg_0||_inf) = 1e-6, so the claim stands. The projected-gradient
    test of the line-search methods applies the same rule. A per-coordinate unit box
    would give -1.2e-6 and reject the claim. The constraint is inactive in both.

    Regression: Prevent box width or coordinate-wise norms from changing L1 stationarity.
    """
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
    """A box bound that holds the design fixed does not end barrier continuation early.

    Parameters
    ----------
    barrier_function : Callable[[FloatArray], FloatArray]
        Logarithmic or inverse barrier applied to nonpositive inequality residuals.
        Cases: ``logarithmic_barrier``, ``inverse_barrier``.
    first_subproblem_value : float
        Analytic first inner merit: 0.4 for the logarithmic barrier or 1.4 for the
        inverse barrier. Cases: ``0.4``, ``1.4``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimize 0.1 * (x - 2)**2 subject to x <= 1 on [0, 3] with a frozen inner solver
    at x = 0. The residual is -1, so both barriers give the gap factor * 1. With
    halving from factor 1, the gap first reaches 1e-6 at factor 2**-20, the 21st
    subproblem. The first subproblem value is 0.4 plus the barrier value at -1: 0
    for -log(-c) and 1 for -1/c. Penalty mode stops at the second subproblem, the
    first one compared with a solved predecessor.

    Regression: Prevent unchanged barrier designs from stopping before a small duality gap.
    """
    problem = OptimizationProblem(
        lambda x: 0.1 * (x[:, 0] - 2.0) ** 2,
        [[0.0]],
        Bounds([0.0], [3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 1.0),
    )
    options = PenaltyOptions(
        barrier_function=barrier_function, stationarity=StationarityOptions(verify=False)
    )
    barrier = penalty_barrier(problem, base_optimizer=_keep_start, barrier=True, options=options)
    penalty = penalty_barrier(problem, base_optimizer=_keep_start, options=options)
    assert barrier.status is OptimizationStatus.CONVERGED
    assert barrier.n_iterations == 21
    assert barrier.history[0].inner_result.objective_value == pytest.approx(
        first_subproblem_value, abs=1e-12
    )
    assert barrier.history[-1].duality_gap == pytest.approx(2.0**-20, rel=1e-6)
    assert penalty.status is OptimizationStatus.CONVERGED
    assert penalty.n_iterations == 2
    assert penalty.history[-1].duality_gap is None


def test_barrier_stationarity_keeps_a_nearby_inequality_active() -> None:
    """A barrier design just inside its active inequality passes the final stationarity
    check.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem minimizes 0.1 * (x - 2)**2 subject to x <= 1 on [0, 3] with a frozen
    inner solver at x = 1 - 5e-6. The duality gap reaches 1e-6 at factor 2**-20, the
    21st subproblem. The residual -5e-6 lies outside the activity tolerance 1e-6, so
    without a multiplier the gradient -0.2 would show as descent.

    The multiplier estimate is factor / 5e-6, about 0.19. Times the row norm 1, it
    exceeds the threshold 1e-3. The inequality therefore counts as active, and the
    claim stands.

    Regression: Prevent nearby inequalities from losing barrier multiplier activity evidence.
    """
    problem = OptimizationProblem(
        lambda x: 0.1 * (x[:, 0] - 2.0) ** 2,
        [[1.0 - 5e-6]],
        Bounds([0.0], [3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 1.0),
    )
    result = penalty_barrier(problem, base_optimizer=_keep_start, barrier=True)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert result.n_iterations == 21


def test_penalty_preserves_inner_stop_and_scalarizes_vectors_per_row() -> None:
    """A stopped scalar or batched inner solver yields the same scalarized merit.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent lost per-row scalarization or explicit inner-stop status.
    """
    problem = _bounded_problem(
        lambda points: np.column_stack((points[:, 0], 2 * points[:, 0])),
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Verify a literal multiresponse sum and return a user-requested stop.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Transformed scalar problem supplied by the outer constrained solver.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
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
    """A solver without the declared barrier capability fails before random trials.

    Parameters
    ----------
    base_optimizer : Callable[[OptimizationProblem], OptimizationResult]
        Injected solver without a declared infinite-objective capability, which
        barrier preflight must reject. Cases: ``steepest_descent``,
        ``partial(differential_evolution)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A barrier assigns infinite merit outside its interior domain. A solver without
    declared support for such values must fail capability validation before model
    work.

    Regression: Prevent undeclared barrier capabilities from reaching model evaluation.
    """

    def objective(points: FloatArray) -> NoReturn:
        """Fail if an incompatible barrier solver reaches model evaluation.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        None
            This callback never returns.

        Raises
        ------
        AssertionError
            Any invocation means that validation failed to reject the input first.

        Notes
        -----
        The barrier capability check must fail before any objective callback runs.
        """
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
    """A declared partial of differential evolution keeps a feasible seed beside
    rejected rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    With zero inner generations, comparison alone must reject infinite transformed
    objectives.

    Regression: Prevent infinite-merit infeasible samples from replacing feasible seeds.
    """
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
    """The default solver supports a barrier problem without extra capability
    configuration.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Fixed bounds leave only x=0.5, so the original objective is exactly its square.

    Regression: Prevent the default barrier solver from rejecting a feasible fully fixed design.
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
    """All constrained solvers approach the active-boundary solution.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    All three methods minimize (x - 2)**2 subject to x <= 1. The constrained optimum
    is one with objective one, despite different local subproblem models.

    Regression: Prevent native constrained methods from losing feasible boundary progress.
    """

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
    """The optimum is the projection of (1, 2) onto x + y = 1: point (0, 1), objective
    2.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constraint multiplier there is 2, above the initial penalty weight 1, so a
    trial can leave the feasible region. The merit ratio test and the penalty
    steering bring the iterates back, and the run converges near the projection.

    The optimum has one active constraint in two variables, so it is not a vertex of
    the linear subproblem. Every step along x + y = 1 has the same linearized merit,
    and the simplex returns a corner of the move box. Only the ratio test limits
    that step.

    On the line, the objective is 2 + 2 * delta**2 at the design (-delta, 1 + delta).
    A trial is accepted when 2 * delta**2 is at most 0.9 times the predicted merit
    decrease. The step to (0, 1) uses a finite-difference Jacobian. It leaves a
    residual of about 8e-12, which predicts a decrease of about 7e-11. The halved
    move limits therefore stop at delta = 2**-18, about 3.8e-6, with an objective
    error of 2.9e-11. The design error follows the accepted move limit, not the
    objective tolerance, so the design check allows 1e-5. The objective and the
    feasibility keep 1e-8.

    Regression: Prevent linearized merit steering from missing the constrained projection minimum.
    """

    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
        [[0.0, 0.0]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(inequality=lambda x: (x[:, 0] + x[:, 1] - 1.0).reshape(-1, 1)),
    )
    result = sequential_linear_programming(problem)
    assert result.status == OptimizationStatus.CONVERGED
    assert_allclose(result.point, [0.0, 1.0], rtol=0.0, atol=1e-5)
    assert result.objective_value == pytest.approx(2.0, abs=1e-8)
    assert result.final_constraints.feasible(1e-8).tolist() == [True]


def test_slp_move_limit_function_overrides_built_in_selection() -> None:
    """An explicit move-limit callback controls the step interval.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The supplied move interval [0.25, 0.30] differs from the default. The local
    decreasing objective must take its upper endpoint 0.30.

    Regression: Prevent built-in move-limit selection from overriding a supplied interval callback.
    """

    def custom_move_limit(
        point: FloatArray,
        move_limit: float | FloatArray,
        lower: FloatArray,
        upper: FloatArray,
    ) -> Bounds:
        """Restrict this single step to a small interval distinct from the default.

        Parameters
        ----------
        point : FloatArray
            Current single-coordinate design at x = 0.25; ignored because this fixture
            supplies a fixed move interval.
        move_limit : float | FloatArray
            Finite scalar or per-coordinate move fraction accepted by the interface but
            ignored by this fixed interval fixture.
        lower : FloatArray
            One-coordinate lower design bound, zero; accepted for interface
            compatibility and unused.
        upper : FloatArray
            One-coordinate upper design bound, three; accepted for interface
            compatibility and unused.

        Returns
        -------
        Bounds
            Controlled coordinate bounds; the move-limit fixture always returns [0.25,
            0.30].

        Notes
        -----
        The explicit interval [0.25, 0.30] differs from the built-in move box. A
        decreasing model must take its upper endpoint.
        """
        return Bounds([0.25], [0.30])

    result = sequential_linear_programming(
        _active_boundary_problem(),
        options=SlpOptions(max_iterations=1, tolerance=2e-4, move_limit=0.5),
        move_limit_function=custom_move_limit,
    )
    assert_allclose(result.point, [0.30], atol=1e-9)
    assert result.final_constraints.feasible()[0]


def test_absolute_move_limits_use_a_fraction_of_the_design_width() -> None:
    """The absolute move parameter is a dimensionless fraction of the design-box width.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For x = 5 in [2, 8] with parameter 0.1, the absolute distance is 0.1 * 6 = 0.6,
    so the box is [4.4, 5.6]. The relative distance is 0.1 * max(5, 1) = 0.5.

    Regression: Prevent absolute width fractions from using relative-coordinate scaling.
    """
    absolute = absolute_move_limits([5.0], 0.1, [2.0], [8.0])
    relative = relative_move_limits([5.0], 0.1, [2.0], [8.0])
    assert_allclose([absolute.lower[0], absolute.upper[0]], [4.4, 5.6], rtol=0.0, atol=1e-12)
    assert_allclose([relative.lower[0], relative.upper[0]], [4.5, 5.5], rtol=0.0, atol=1e-12)


def _unbounded_half_plane_problem() -> OptimizationProblem:
    """Return min (x0 - 2)**2 + (x1 + 1)**2 subject to x0 + x1 <= 0 on an unbounded
    box.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The constrained optimum is the projection of (2, -1) onto the line x0 + x1 = 0:
    (1.5, -1.5).
    """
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
    """sequential linear programming (SLP), sequential quadratic programming (SQP),
    augmented Lagrangian, and penalty with quasi-Newton solve an unbounded problem.

    Parameters
    ----------
    solver : Callable[[OptimizationProblem], ConstrainedOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``sequential_linear_programming``,
        ``sequential_quadratic_programming``, ``augmented_lagrangian``,
        ``partial(penalty_barrier, base_optimizer=quasi_newton)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each method needs a finite box only where its steps need one. The SLP relative
    move box is finite. The SQP subproblem has free coordinates. The quasi-Newton
    inner solves accept rays without a bound.

    Regression: Prevent outward infinite bounds from breaking constrained step construction.
    """
    result = solver(_unbounded_half_plane_problem())
    assert_allclose(result.point, [1.5, -1.5], atol=1e-4)
    assert result.feasible is True


def test_slp_absolute_move_limits_reject_an_infinite_width() -> None:
    """Absolute move limits scale by the design width, so an infinite width gives no
    move box.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Absolute move distance multiplies the design-box width. An infinite width cannot
    define the finite local box required by this linear subproblem policy.

    Regression: Prevent infinite design widths from defining an invalid absolute move box.
    """
    with pytest.raises(ValueError, match="move box must be finite"):
        sequential_linear_programming(_unbounded_half_plane_problem(), relative_move_limit=False)


def test_slp_restores_an_equality_outside_the_first_move_box() -> None:
    """An infeasible start moves through infeasible designs to the equality x = 2.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first move box from x = 0 reaches only x = 0.5, so no step can satisfy the
    linearized equality. The elastic linear program still gives a step that reduces
    the violation, and the steering raises the penalty weight above its initial
    value 1 before the run converges.

    Regression: Prevent distant equalities from stopping elastic feasibility restoration.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [0.0],
        [0.0],
        [3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 2.0),
    )
    result = sequential_linear_programming(problem)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-8)
    assert max(record.penalty_weight for record in result.history) > 1.0


def test_slp_solves_an_elastic_lp_whose_slope_rounds_above_the_penalty_weight() -> None:
    """Default SLP converges when an elastic column keeps a rounding-level negative reduced cost.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem is ``min x0 + x1`` subject to ``x0**2 + x1**2 <= 2`` and ``x0 = x1`` on
    ``[-3, 3]**2``, from (0.5, 0.5), with an analytic Jacobian. The numerical objective gradient is
    about ``1 + 5e-12``, just above the penalty weight 1. The recovered dual of the first elastic
    LP then leaves the equality elastic variable v a reduced cost of about ``-5e-12``. Without a
    finite upper bound on v, the simplex dual certificate cannot bound that gain and rejects the
    optimal tableau. The finite elastic bounds keep the optimum, and the run converges to the
    minimizer (-1, -1).

    Regression: SLP stops at iteration 1 with NUMERICAL_ERROR, because an elastic variable without
    an upper bound prevents a verified simplex dual lower bound.
    """

    def jacobian(problem: OptimizationProblem, point: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the analytic inequality and equality Jacobians at one design.

        Parameters
        ----------
        problem : OptimizationProblem
            Solved problem (unused by this exact model).
        point : FloatArray
            Design with shape (2,).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            The rows ``[2 x0, 2 x1]`` and ``[1, -1]``.
        """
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
    result = sequential_linear_programming(problem, jacobian_function=jacobian)
    assert result.subproblem_failure is None
    assert result.status is OptimizationStatus.CONVERGED
    assert_allclose(result.point, [-1.0, -1.0], atol=1e-6)


def test_slp_solves_an_elastic_lp_whose_bounded_elastic_cost_would_overflow() -> None:
    """Default SLP converges when an elastic bound times the penalty weight overflows float64.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem is ``min -x`` subject to ``1e300 * x = 0`` on ``[-1, 1]`` from x = 0, with the
    penalty weight ``1e10`` and analytic derivatives. The equality elastic variables would have
    the upper bound ``2e300`` in the move box. The simplex scales a bounded column by its bound,
    so the scaled elastic cost ``1e10 * 2e300`` overflows. These variables stay unbounded above,
    and the run converges at the feasible design x = 0.

    Regression: SLP raises ``ValueError("simplex objective scaling exceeds finite precision.")``
    on a problem that it solves with unbounded elastic variables.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: -points[:, 0],
        [0.0],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(equality=lambda points: 1e300 * points[:, :1]),
    )
    result = sequential_linear_programming(
        problem,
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
    """Steering solves the violation-only LP only for a step that keeps a linearized violation.

    Parameters
    ----------
    slope : float
        Objective slope of ``slope * x``. Cases: ``1.0``, ``-10.0``.
    violation_only_lps : int
        Expected number of violation-only LPs in the first iteration. Cases: ``0``, ``1``.
    elastic_lps : int
        Expected number of all elastic LPs in the first iteration. Cases: ``1``, ``4``.
    weight : float
        Expected steered penalty weight. Cases: ``1.0``, ``100.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The start x = 1 violates ``x <= 0.5`` by 0.5, and the move box is [0.5, 1.5]. With slope 1,
    the first LP (weight 1) steps to x = 0.5 and removes the linearized violation, so steering
    needs no largest possible reduction. With slope -10, the weight-1 step goes to x = 1.5 and
    keeps a violation; the violation-only LP shows that x = 0.5 removes it, and the weight rises to
    100 (weights 10 and 100 need one LP each) before the step reaches x = 0.5.

    Regression: SLP solved an unneeded violation-only LP in every steered trial.
    """
    programs: list[LinearProgram] = []

    def recording_solver(program: LinearProgram) -> OptimizationResult:
        """Record one elastic LP and solve it with the default simplex.

        Parameters
        ----------
        program : LinearProgram
            Elastic LP in the variables ``[d, t]``.

        Returns
        -------
        OptimizationResult
            The simplex result.
        """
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
    """A constraint that no design satisfies ends with INFEASIBLE, not with a false
    success.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The elastic linear program absorbs the constant violation 1, so the method
    minimizes the objective x**2 and reaches x = 0. There the linearized merit
    predicts no decrease: the zero step would repeat, and the stopping rule passed
    at an infeasible design.

    Regression: Prevent a zero step at an impossible constraint from being reported as success.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1))),
    )
    result = sequential_linear_programming(problem)
    assert result.status == OptimizationStatus.INFEASIBLE
    assert not result.success
    assert_allclose(result.point, [0.0], atol=1e-12)


def test_slp_inner_pivot_limit_is_a_subproblem_failure() -> None:
    """An LP pivot limit stops SLP with NUMERICAL_ERROR, not with an outer iteration limit.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Zero simplex pivots cannot solve the first elastic LP, so the run stops before any outer
    iteration completes. The LP limit is not an SLP budget stop, so ``budget_exhausted`` stays
    False. The result keeps the failed LP with its own MAX_ITERATIONS status.

    Regression: Prevent an inner LP pivot limit from becoming the outer MAX_ITERATIONS status.
    """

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
    """Objective-only probes leave fewer constraint rows than objective rows.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``sequential_quadratic_programming``,
        ``method_of_moving_asymptotes``, ``sequential_linear_programming``,
        ``partial(penalty_barrier, base_optimizer=quasi_newton)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The analytic optimum of (x - 1)**2 subject to x <= 0.5 is x = 0.5 with objective
    0.25. The objective slope there is 1. The default objective-change tolerance
    1e-6 therefore matches a design and objective tolerance of 1e-6. The analytic
    Jacobian removes constraint finite differences. Constraint rows then come only
    from iterates, merit trials, and final checks. Objective gradient probes add
    objective rows. An evaluator that also called the constraints at each objective
    probe would make the constraint count at least the objective count. The penalty
    subproblems of ``penalty_barrier`` call both callbacks for every row, so there the
    outer objective evaluations and the final gradient probes make the difference.

    Regression: Prevent objective derivative probes and outer objective evaluations from
    calling independent constraints.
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
    """A numerical Jacobian adds 2 probe designs per variable, each calling both
    callbacks once.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x0 - 1)**2 + (x1 - 2)**2 subject to x0 + x1 <= 2 and x0 = x1 is
    (1, 1). The constraints are linear, so one accepted sequential linear
    programming (SLP) trial reaches it with either Jacobian. Both runs then evaluate
    the same designs, apart from the stencil probes. The interior start (0.5, 0.5)
    gives central stencils with 2 probes per variable. With 2 variables and 2
    callbacks, the numerical route adds 2 * 2 * 2 = 8 constraint rows.

    Regression: Prevent repeated constraint callback work at identical Jacobian probes.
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
    assert numerical.counts.constraints - analytic.counts.constraints == 2 * 2 * 2


def test_constrained_stationarity_uses_scalarized_vector_objective() -> None:
    """Opposing objective columns are checked using the same sum as the solve.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Summing the vector objective columns -x and 2*x gives x. At lower bound zero,
    this scalarized objective has no feasible descent direction.

    Regression: Prevent final stationarity from changing the solve's vector scalarization.
    """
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
    """Analytic providers remain authoritative during convergence verification.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The caller deliberately supplies a zero gradient provider. Final verification
    must use that selected provider instead of silently recomputing a different
    finite-difference gradient.

    Regression: Prevent final verification from replacing selected analytic derivatives.
    """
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
    """A zero outer budget evaluates the initial design without claiming first-order
    optimality.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Evaluating a design alone cannot establish optimality without a stationarity
    check.

    Regression: Prevent zero constrained iterations from claiming unverified first-order optimality.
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
    """Negative objective curvature produces a real step and a valid first-order
    optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The Hessian of -x**2 is -2. The diagonal shift raises it to the floor 1e-8, so
    the shift is about 2 and the result reports it. The strict policy passes -2
    unchanged, and the quadratic program rejects the indefinite model.

    Regression: Prevent failed curvature safeguards or bypassed strict-Hessian rejection.
    """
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
    assert result.curvature_modification_count >= 1
    assert result.maximum_curvature_shift == pytest.approx(2.0, abs=1e-6)
    assert result.history[0].curvature_shift == pytest.approx(2.0, abs=1e-6)
    with pytest.raises(ValueError, match="positive semidefinite"):
        sequential_quadratic_programming(
            problem, options=SqpOptions(max_iterations=5, curvature_policy="strict")
        )


def test_sqp_rejected_merit_search_keeps_the_design_and_stops() -> None:
    """A rejected line search does not move the design, and the run stops without
    convergence.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    From x = 0.25 on (x - 2)**2 with x <= 1, the step model reaches x = 1 with the
    multiplier lambda = 2. The merit weight is lambda + max(1, lambda) = 4, strictly
    above the multiplier.

    Regression: Prevent rejected merit searches from moving the design or claiming convergence.
    """

    def reject(
        merit: Callable[[FloatArray], float],
        point: FloatArray,
        direction: FloatArray,
        maximum: float,
        *,
        starting_value: float,
        directional_derivative: float,
    ) -> LineSearchResult:
        """Return the full step, but report that the search rejected it.

        Parameters
        ----------
        merit : Callable[[FloatArray], float]
            Scalar merit callback required by the line-search interface; this controlled
            search does not evaluate it.
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.
        direction : FloatArray
            Finite line-search direction, accepted by the callback interface but unused
            by this controlled search.
        maximum : float
            Nonnegative permitted step length; cap the fixture's fixed step at this
            value.
        starting_value : float
            Known value at the start of the line, passed by the solver; unused here.
        directional_derivative : float
            Known slope along the direction at the start, passed by the solver; unused here.

        Returns
        -------
        LineSearchResult
            Controlled step length, empty trial history, and the explicitly selected
            acceptance flag.

        Notes
        -----
        The literal output is ``LineSearchResult(step_size=maximum, iterations=(),
        converged=False)``.
        """
        return LineSearchResult(step_size=maximum, iterations=(), converged=False)

    problem = _active_boundary_problem()
    result = sequential_quadratic_programming(problem, line_search_function=reject)
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success
    assert_allclose(result.point, [0.25], atol=0.0)
    assert result.history[0].step_size == 0.0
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
    """A failed step subproblem stops sequential quadratic programming (SQP) at the
    start with its own status and evidence.

    Parameters
    ----------
    qp_status : OptimizationStatus
        Injected failed quadratic-program status; this is not an outer iteration
        budget. Cases: ``OptimizationStatus.MAX_ITERATIONS``,
        ``OptimizationStatus.UNBOUNDED``, ``OptimizationStatus.INFEASIBLE``.
    sqp_status : OptimizationStatus
        Expected sequential quadratic programming status after the injected
        subproblem failure. Cases: ``OptimizationStatus.NUMERICAL_ERROR``,
        ``OptimizationStatus.NO_FEASIBLE_STEP``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The fixture QP solver reports ``qp_status`` without success. An infeasible
    linearization gives NO_FEASIBLE_STEP. A QP iteration limit or an unbounded QP
    model is not an SQP budget stop or an unbounded objective. Both therefore give
    NUMERICAL_ERROR, and ``budget_exhausted`` stays False. The result keeps the
    failed QP result.

    Regression: Prevent failed quadratic models from becoming outer budget stops.
    """
    failures: list[QuadraticProgrammingResult] = []

    def failing_solver(program: QuadraticProgram, start: FloatArray) -> QuadraticProgrammingResult:
        """Solve the step model, then report it as failed with the requested status.

        Parameters
        ----------
        program : QuadraticProgram
            Convex quadratic step program solved before its result status is
            deliberately replaced.
        start : FloatArray
            Finite initial design of the quadratic step subproblem.

        Returns
        -------
        QuadraticProgrammingResult
            Solved quadratic-program record with deliberately injected failure status
            and retained numerical evidence.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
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
    """Strict merit weights give an infeasible linear start a useful restoring step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The equality fixes x = 1 from an infeasible start zero. Strict merit weights
    must reward restoring that equality despite an increase in the raw linear
    objective.

    Regression: Prevent insufficient merit weights from blocking restoration of a linear equality.
    """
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
    """Callbacks that overwrite one output array give the same Broyden-Fletcher-
    Goldfarb-Shanno (BFGS) iterates as fresh arrays.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    BFGS uses differences between successive gradients and Jacobians. Stored
    derivative evidence must be copied before a later callback overwrites the same
    output buffer.

    Regression: Prevent reused callback output buffers from corrupting stored BFGS gradient changes.
    """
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
        """Run two short Broyden-Fletcher-Goldfarb-Shanno (BFGS) iterations; return the
        retained designs.

        Parameters
        ----------
        reuse : bool
            True returns the same overwritten derivative buffers; False returns fresh
            copies with identical values.

        Returns
        -------
        FloatArray
            Retained two-coordinate designs from the short sequential quadratic
            programming run, one row per completed iteration.

        Notes
        -----
        The literal output is ``np.array([record.point for record in result.history])``.
        """
        gradient_buffer = np.zeros(2)
        jacobian_buffer = np.zeros((1, 2))

        def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
            """Return the exact objective gradient (x, 4 y).

            Parameters
            ----------
            scalar : Callable[[FloatArray], float]
                Scalar objective callback required by the derivative or line-search
                interface; analytic fixtures do not call it.
            point : FloatArray
                Finite real design vector, shape (2,), for the stated polynomial or
                derivative callback.

            Returns
            -------
            FloatArray
                Gradient vector [x, 4*y], shape (2,). It is the reused buffer or a copy,
                according to the captured reuse flag.

            Notes
            -----
            The literal output is ``gradient_buffer if reuse else gradient_buffer.copy()``.
            """
            gradient_buffer[:] = [point[0], 4.0 * point[1]]
            return gradient_buffer if reuse else gradient_buffer.copy()

        def jacobian(
            problem: OptimizationProblem, point: FloatArray
        ) -> tuple[FloatArray, FloatArray]:
            """Return no inequality rows and the equality Jacobian row (2 x, 1).

            Parameters
            ----------
            problem : OptimizationProblem
                Optimization problem whose callbacks, bounds, and initial design the fixture
                uses.
            point : FloatArray
                Finite real design vector, shape (2,), for the stated polynomial or
                derivative callback.

            Returns
            -------
            tuple[FloatArray, FloatArray]
                Empty inequality Jacobian of shape (0, 2), followed by equality row [2*x, 1]
                of shape (1, 2). Reuse affects only buffer ownership.

            Notes
            -----
            The literal output is ``(np.empty((0, 2)), jacobian_buffer if reuse else
            jacobian_buffer.copy())``.
            """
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
            """Accept a fixed short step, so the second step depends on the Broyden-Fletcher-
            Goldfarb-Shanno (BFGS) update.

            Parameters
            ----------
            merit : Callable[[FloatArray], float]
                Scalar merit callback required by the line-search interface; this controlled
                search does not evaluate it.
            point : FloatArray
                Finite real design vector, shape (2,), for the stated polynomial or
                derivative callback.
            direction : FloatArray
                Finite line-search direction, accepted by the callback interface but unused
                by this controlled search.
            maximum : float
                Nonnegative permitted step length; cap the fixture's fixed step at this
                value.
            starting_value : float
                Known value at the start of the line, passed by the solver; unused here.
            directional_derivative : float
                Known slope along the direction at the start, passed by the solver; unused here.

            Returns
            -------
            LineSearchResult
                Controlled step length, empty trial history, and the explicitly selected
                acceptance flag.

            Notes
            -----
            The literal output is ``LineSearchResult(step_size=min(0.1, maximum),
            iterations=(), converged=True)``.
            """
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
    """A failed nonlinear step reports no feasible step, not a certified infeasible
    model.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The nonlinear inequality x**2 + 1 <= 0 has a failed local linearization. A local
    subproblem failure alone supplies no general nonlinear infeasibility
    certificate.

    Regression: Prevent failed linearized steps from certifying nonlinear infeasibility.
    """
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
    """The real reciprocal solver reaches an analytic feasible constrained minimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Projecting (0.3, 0.7) onto x + y = 0.8 gives (0.2, 0.6). Both inequalities are
    inactive there, and the squared objective is 0.02.

    Regression: Prevent reciprocal solves from losing inequalities or the equality optimum.
    """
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
    """An irrelevant fixed coordinate does not alter reciprocal optimization.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Adding an irrelevant coordinate fixed at seven must leave the free problem
    unchanged. Fixed coordinates must be removed before reciprocal denominators are
    formed.

    Regression: Prevent fixed coordinates from changing reciprocal solves or causing NaNs.
    """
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
    """Reach an optimum strictly inside the move bounds.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimize ``(x - 0.3)**2`` subject to the inactive ``x - 0.9 <= 0`` on [0, 1]
    from x = 0.8. The coefficients of Svanberg (2007) give each coordinate an upper
    and a lower reciprocal term, so a step can stop inside its move bounds. Near the
    optimum the approximation curvature is about ``4 * raa0 / (w * d)`` for the
    asymptote distance d and the design width w = 1. The error shrinks when this
    exceeds half the objective curvature 2. The distance d can contract to 0.01, so
    convergence needs raa0 above ``0.01 * 2 / 8 = 2.5e-3`` (see the module theory).
    The test uses the default ``raa0 = 1e-2``. The run must converge with a passed
    stationarity check.

    Regression: Prevent weak approximation curvature from blocking interior convergence.
    """
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2,
        [[0.8]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.9),
    )
    result = method_of_moving_asymptotes(problem)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.converged
    np.testing.assert_allclose(result.point, [0.3], atol=1e-4)
    assert result.objective_value == pytest.approx(0.0, abs=1e-8)


def test_mma_records_reproduce_the_reciprocal_approximation() -> None:
    """Each MMA record holds the reciprocal coefficients that match value and gradient at x.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem ``min (x1 - 0.3)^2 + (x2 - 0.6)^2`` subject to ``x1 + x2 - 1.5 <= 0`` on
    [0, 1]^2 starts at [0.5, 0.5] with exact derivatives, so the model uses the analytic
    gradient and the Jacobian row [1, 1]. Record k was built at the design x before the
    iteration: the start for record 1, else the point of record k - 1. Its reciprocal rows
    satisfy ``r + sum(p / (U - x) + q / (x - L)) = f(x)`` and
    ``p / (U - x)^2 - q / (x - L)^2 = df`` for the objective row and the inequality row.

    Regression: the record omits or misstates the approximation that produced the step.
    """

    def objective(rows: FloatArray) -> FloatArray:
        """Return the shifted squared distance of each design row.

        Parameters
        ----------
        rows : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            Objective values, shape (n_rows,).
        """
        return (rows[:, 0] - 0.3) ** 2 + (rows[:, 1] - 0.6) ** 2

    def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Return the exact objective gradient.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Solver scalar (unused by this exact gradient).
        point : FloatArray
            Design, shape (2,).

        Returns
        -------
        FloatArray
            Gradient ``[2 (x1 - 0.3), 2 (x2 - 0.6)]``.
        """
        return np.array([2.0 * (point[0] - 0.3), 2.0 * (point[1] - 0.6)])

    def jacobian(problem: OptimizationProblem, point: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the exact inequality Jacobian and the empty equality Jacobian.

        Parameters
        ----------
        problem : OptimizationProblem
            Solved problem (unused by this exact model).
        point : FloatArray
            Design, shape (2,).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            The row [[1, 1]] and an empty (0, 2) matrix.
        """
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
    """A fully fixed model is a legitimate bounded optimization problem.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The singleton design seven satisfies the inactive inequality. No feasible
    descent exists, and its original objective is (7 - 2)**2 = 25.

    Regression: Prevent fully fixed reciprocal models from giving nonfinite stationary results.
    """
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
    """An initial asymptote fraction of 5 widths is clamped to the largest distance, 1
    width.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The current design is 0.8 and the permitted maximum asymptote distance is one
    box width. Clamping therefore gives lower -0.2 and upper 1.8.

    Regression: Prevent initial asymptotes from exceeding configured width fractions.
    """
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
    np.testing.assert_allclose(result.history[0].lower_asymptote, [-0.2], atol=1e-15)
    np.testing.assert_allclose(result.history[0].upper_asymptote, [1.8], atol=1e-15)


def test_mma_asymptote_controls_accept_both_endpoints_of_their_domains() -> None:
    """asymptote_update lies in (0, 1] and asymptote_relaxation_exponent is at least
    zero.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The update 1 keeps the asymptote distances fixed. The exponent 0 disables
    relaxation. Both define valid method of moving asymptotes (MMA) variants. Values
    outside the domains raise ValueError.

    Regression: Prevent rejected valid asymptote endpoints or accepted out-of-domain controls.
    """
    MmaOptions(asymptote_update=1.0, asymptote_relaxation_exponent=0.0)
    for name, value in (
        ("asymptote_update", 0.0),
        ("asymptote_update", 1.5),
        ("asymptote_relaxation_exponent", -1.0),
    ):
        with pytest.raises(ValueError, match=name):
            MmaOptions(**{name: value})


def test_mma_impossible_constraint_keeps_a_feasible_subproblem() -> None:
    """A constraint that no design satisfies does not stop the run at its first
    subproblem.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The artificial variable y absorbs the constant violation 1, so every subproblem
    is feasible and the objective x**2 still decreases. The final feasibility signal
    reports the violation.

    The constraint g = 1 has zero gradient, so the Svanberg 2007 coefficients reduce
    to p = rho * (U - x_k)**2 and q = rho * (x_k - L)**2 with rho = raa0 / w. The
    approximation equals 1 at the expansion point x_k. Away from that point, it rises
    by rho * (x - x_k)**2 * (U - L) / ((U - x) * (x - L)). The cost 1000 * y makes y
    equal this approximated value at the subproblem design, slightly above the true
    violation 1.

    Regression: Prevent impossible constraints from defeating relaxed subproblem feasibility.
    """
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
    """A reciprocal inequality moves the separable subproblem minimizer to its
    boundary.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The reciprocal inequality requires x >= 0.5, while the objective increases above
    zero. Thus x = 0.5 gives 16/15 with zero artificial slack under a sufficiently
    large penalty.

    Regression: Prevent reciprocal solves from losing the boundary optimum or exact penalty.
    """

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
    """The Schur-complement Newton system reaches the subproblem solution of the full system.

    Parameters
    ----------
    dimension : int
        Number of design variables n.
    rows : int
        Number of inequality rows m. The two cases select the two eliminations: dx for
        ``m <= n`` and dlam for ``m > n``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both systems give the same Newton direction in exact arithmetic, so the subproblem minimizer
    agrees up to rounding. The coefficients make every row active-capable, so the multipliers
    enter the solution.

    Regression: Prevent a wrong sign or block in the Schur elimination of the MMA Newton step.
    """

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
    """A negative coefficient makes a reciprocal term concave, so the subproblem is not
    convex.

    Parameters
    ----------
    positive : list[list[float]]
        Reciprocal coefficients divided by upper-asymptote distance; a negative
        entry is intentionally invalid. Cases: ``[[-1.0], [0.0]]``, ``[[1.0],
        [0.0]]``.
    negative : list[list[float]]
        Reciprocal coefficients divided by lower-asymptote distance; a negative
        entry is intentionally invalid. Cases: ``[[1.0], [1.0]]``, ``[[1.0],
        [-1.0]]``.
    candidate : list[float] | None
        Injected inner design or combined design/artificial vector, intentionally
        malformed in the selected case. Cases: ``None``, ``[0.5, 0.0, 0.0]``,
        ``[1.5, 0.0]``.
    error : str
        Expected exception class or message fragment for the selected invalid-domain
        case. Cases: ``'nonnegative'``, ``'one finite design'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A custom solver returns ``w = [x, y]``, here one design variable and one
    artificial variable. A w with another length, or a design outside the subproblem
    bounds [-1, 1], is not a solution and raises ValueError.

    Regression: Prevent negative reciprocal coefficients or malformed custom-solver designs.
    """

    def run() -> MmaSubproblemResult:
        """Solve the analytic subproblem with the case coefficients and optional candidate.

        This function takes no arguments.

        Returns
        -------
        MmaSubproblemResult
            Reciprocal subproblem result if validation accepts the supplied coefficients
            and optional injected design.

        Notes
        -----
        The fixture controls the returned evidence explicitly. Its status is test input
        and does not certify an independent production solve.
        """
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


def test_mma_reported_subproblem_failure_stops_with_numerical_error() -> None:
    """A subproblem solver that reports failure ends the run at the last accepted
    design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A custom subproblem solver explicitly returns success False. The outer method
    must keep start 0.8 and report numerical failure rather than accept that
    proposal.

    Regression: Prevent subproblem failure from moving the last accepted outer design.
    """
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
    """A pole that rounds onto the design stops the run before any reciprocal division.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At x = 1e16 the float64 spacing is 2. The first asymptote x - 0.5 * width with width 2 rounds
    back to x, so the reciprocal term has a zero denominator.

    Regression: The collision gave infinite residuals and the status NUMERICAL_ERROR.
    """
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
    """The start design costs one objective row, and each evaluated row lies inside the box.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x - 2)**2 with x <= 1 lies on the bound. The BFGS start has no Hessian probes,
    the gradient reuses the start value, and the merit search receives it, so no later row
    repeats the start design.

    Regression: Each merit search evaluated the start again and did not clip its trials.
    """
    rows: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the rows and return (x - 2)**2.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 1).

        Returns
        -------
        FloatArray
            Objective per row, shape (n_rows,).
        """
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
    assert sum(float(row[0]) == 0.0 for row in rows) == 1
    assert all(0.0 <= float(row[0]) <= 1.0 for row in rows)
    assert 0.0 < result.point[0] <= 1.0


def test_sqp_observation_reuse_keeps_the_iterates_and_saves_rows() -> None:
    """Reused endpoint and Hessian-center observations give the same run with fewer rows.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The curved inequality is active at the solution, so later iterations use the Lagrangian
    Hessian with nonzero multipliers. The model is deterministic, so a reused observation equals a
    fresh one: both runs visit the same designs and end with the same design and status. The
    default run evaluates no design that the run without reuse evaluates only once, so it needs
    fewer objective and constraint rows.

    Regression: Prevent the reuse from changing SQP iterates, or the switch from restoring the
    fresh evaluations.
    """
    designs: dict[bool, list[bytes]] = {True: [], False: []}

    def make_problem(reuse: bool) -> OptimizationProblem:
        """Return the curved test problem whose objective records its rows under ``reuse``.

        Parameters
        ----------
        reuse : bool
            Key of the row list that the objective appends to.

        Returns
        -------
        OptimizationProblem
            Minimize ``(x0 - 2)**2 + (x1 - 1)**2`` subject to ``x0**2 + x1**2 <= 1`` on
            ``[-2, 2]**2``, from ``[0.5, 0]``.
        """

        def objective(points: FloatArray) -> FloatArray:
            """Record each row and return the squared distance to ``[2, 1]``.

            Parameters
            ----------
            points : FloatArray
                Design rows, shape (n_rows, 2).

            Returns
            -------
            FloatArray
                Objective per row, shape (n_rows,).
            """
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
    """Two default runs agree, and successive subproblems draw different populations.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Each inner differential evolution drew fresh entropy, so a rerun differed. A seed
    bound to the inner options would repeat one stream in every subproblem.
    """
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
    """SQP with batched derivative probes reaches the same design with the same rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x0 - 1)**2 + (x1 - 2)**2 subject to x0**2 + x1**2 <= 2 lies on the
    circle. The objective and the constraint treat their rows independently, so the batch
    form gives the same gradients, Jacobians, Hessians, and final stationarity check. The
    run, the design, and the row counts are then identical. Each derivative sweep is one call
    instead of one call per probe, so both batch counts fall.

    Regression: Prevent the batch switch of the derivative policy from changing an SQP run
    or from leaving a derivative sweep with one probe per call.
    """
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
    """Armijo merit search of SQP accepts a feasibility-restoring step that raises f.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimize x subject to 1 - x <= 0 from the infeasible start x = 0. The step d = 1 raises the
    objective (g @ d = 1), but the merit weight w = 2 makes the L1 merit slope
    1 + 2 * (-1) = -1 negative. With the merit slope the Armijo test accepts the unit step and
    the run converges at x = 1. With the objective slope alone the search would return step
    zero, and the run could not leave the infeasible start.

    Regression: Prevent the Armijo merit search from using the objective slope in place of the
    merit slope.
    """
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.0]],
        Bounds([-5.0], [5.0]),
        NonlinearConstraints(inequality=lambda x: 1.0 - x[:, :1]),
    )
    result = sequential_quadratic_programming(
        problem, options=SqpOptions(line_search_options=BacktrackingOptions())
    )
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-8)
    first_search = result.history[0].line_search
    assert first_search is not None
    assert all(trial.search_type == "backtracking" for trial in first_search.iterations)


def test_two_point_derivatives_keep_the_slp_solution_with_fewer_rows() -> None:
    """SLP with two-point derivatives reaches the same design with fewer callback rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x0 - 1)**2 + (x1 - 2)**2 subject to x0**2 + x1**2 <= 2 is
    (1, 2) / sqrt(2.5) * sqrt(2). One-sided differences with the matching step sqrt(eps) have a
    relative error near 1e-8, enough for the same converged design. Each iteration then needs one
    probe per variable instead of two for the objective and for the constraint.

    Regression: Prevent the two-point stencil option from failing to reach the SLP iterations
    or from changing the converged solution.
    """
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
    """The stationarity check at an unchanged final design makes no derivative rows.

    Parameters
    ----------
    method : str
        Constrained solver of the case: ``"slp"`` or ``"sqp"``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x0 - 1)**2 + (x1 - 2)**2 subject to x0 + x1 <= 2 and x0 = x1 is (1, 1). The
    constraints are linear, so the first step reaches it, and the second iteration ends with a
    zero step at the design of its linearization. The default check then reuses that gradient
    and those Jacobians. A fresh check estimates them again at the same design: two central
    probes per variable for the objective (4 rows) and for each of the two constraint callbacks
    (8 rows), and one more gradient evaluation. The verdict and the design are the same.

    Regression: Prevent the final check from estimating derivatives that the last iteration
    already computed at the same design, or from reusing them after the reuse is turned off.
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
    assert fresh.counts.objective - reused.counts.objective == 2 * 2
    assert fresh.counts.constraints - reused.counts.constraints == 2 * 2 * 2
    assert reused.counts.gradient is not None and fresh.counts.gradient is not None
    assert fresh.counts.gradient - reused.counts.gradient == 1


def test_augmented_lagrangian_reuses_the_inner_start_and_endpoint_observations() -> None:
    """The observation memo saves the start and endpoint rows of every inner solve.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x0 - 1)**2 + (x1 - 2)**2 subject to x0**2 + x1**2 <= 2 lies on the circle.
    Each inner quasi-Newton solve starts at the accepted design, whose values the outer loop
    holds, and returns a design that it evaluated. The memo answers both, so every outer
    iteration needs one objective row and one constraint row fewer at each end. The model is
    deterministic, so the runs agree bit for bit. Without reuse, every request reaches the
    callbacks.

    Regression: Prevent the observation reuse from changing the augmented Lagrangian run, from
    reaching the callbacks for known designs, or from staying on after it is turned off.
    """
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
    saved = 2 * reused.n_iterations
    assert all(record.reused_rows == 2 for record in reused.history)
    assert all(record.reused_rows == 0 for record in fresh.history)
    assert fresh.counts.objective - reused.counts.objective == saved
    assert fresh.counts.constraints - reused.counts.constraints == saved


def test_augmented_lagrangian_observation_reuse_answers_an_empty_inner_request() -> None:
    """An inner request without rows gets an empty answer, with or without observation reuse.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A custom inner optimizer first asks the subproblem objective for zero design rows, a valid
    batch, and then runs one quasi-Newton iteration. The problem has one inequality and one
    equality, so the empty residual blocks need their known widths. The memo knows the answer
    without a callback: no row is unknown. Both runs then agree bit for bit, because the empty
    request changes no evaluated value.

    Regression: Prevent the observation memo from failing on a zero-row request that the run
    without reuse accepts.
    """
    empty_calls: list[str] = []

    def objective(x: FloatArray) -> FloatArray:
        """Return x0**2 + x1**2 per row and record an empty call.

        Parameters
        ----------
        x : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            One value per row, shape (n_rows,).
        """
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
        """Ask for zero rows, then run one quasi-Newton iteration.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Augmented-Lagrangian subproblem of one outer iteration.

        Returns
        -------
        OptimizationResult
            Result of the quasi-Newton iteration.
        """
        answers.append(np.asarray(subproblem.objective(np.empty((0, 2)))).shape)
        return quasi_newton(subproblem, options=LocalOptions(max_iterations=1))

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
