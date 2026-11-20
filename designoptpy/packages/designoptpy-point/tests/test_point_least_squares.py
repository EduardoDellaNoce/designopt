# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Gauss-Newton and Levenberg-Marquardt fits against analytic and controlled residuals.

A least-squares optimum can have nonzero residuals when observations are inconsistent.
Linear models give exact Gauss-Newton steps. Damped models give known Levenberg-Marquardt
reductions.
Rejected trials, sparse histories, and derivative probes must keep values, status, and work counts.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
)
from designoptpy.point.methods.gauss_newton import GaussNewtonOptions, gauss_newton
from designoptpy.point.methods.levenberg_marquardt import (
    LevenbergMarquardtOptions,
    levenberg_marquardt,
)
from designoptpy.point.problem import Bounds, EvaluationBudget, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus

type LeastSquaresSolver = Callable[..., LeastSquaresResult]


def _linear_fit() -> LeastSquaresProblem:
    """Fit x to observations 1 and 3; minimizer 2 has irreducible cost 1.

    No explicit inputs.

    Returns
    -------
    LeastSquaresProblem
        Residual model with observations one and three and an analytic two-row Jacobian.

    Notes
    -----
    The cost is half of (x - 1)**2 + (x - 3)**2. Differentiation gives the stationary mean x
    = 2.
    """
    return LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
        jacobian=lambda point: np.ones((2, 1)),
    )


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_linear_fit_reaches_nonzero_residual_stationary_solution(
    solver: LeastSquaresSolver,
) -> None:
    """Both methods find the mean without requiring residuals to vanish.

    Regression: Least-squares convergence must not require every residual to vanish.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The stationary fit to observations one and three is their mean two; half the squared
    residual norm is one.
    """
    result = solver(_linear_fit())
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-8)
    assert_allclose(result.final_residuals, [1.0, -1.0], atol=1e-8)
    assert_allclose(result.objective_value, 1.0, atol=1e-12)
    assert np.all(np.diff(result.objective_history) <= 1e-12)


def test_gauss_newton_linear_step_is_minimum_norm_solution() -> None:
    """The full step solves an overdetermined affine (linear terms plus a constant) model in
    one iteration.

    Regression: Gauss-Newton must take the exact minimum-norm full step for affine residuals.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The linearized residual model is exact for affine residuals, so one full step reaches
    its least-squares solution. The second permitted pass only tests stationarity there.
    """
    result = gauss_newton(_linear_fit(), options=GaussNewtonOptions(max_iterations=2))
    assert result.success
    assert result.n_iterations == 1
    first = result.history[0]
    assert_allclose(first.starting_point, [0.0], atol=1e-12)
    assert_allclose(first.residuals, [-1.0, -3.0], atol=1e-12)
    assert_allclose(first.gradient, [-4.0], atol=1e-12)
    assert_allclose(first.search_direction, [2.0], atol=1e-12)
    assert_allclose(first.step_size, 1.0, atol=1e-12)
    assert_allclose(first.point, [2.0], atol=1e-12)


def test_lm_first_damped_step_has_hand_computed_model_agreement() -> None:
    """For J=1, r=-2 and damping=1 the step is 1 and reduction is 1.5.

    Regression: Damped-step evidence must retain the actual and predicted residual-cost reductions.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Damping changes model curvature, which changes the trial step and predicted reduction.
    """
    problem = LeastSquaresProblem(
        lambda points: points - 2.0, np.array([0.0]), jacobian=lambda point: np.ones((1, 1))
    )
    result = levenberg_marquardt(
        problem, options=LevenbergMarquardtOptions(initial_damping=1.0, max_iterations=1)
    )
    first = result.history[0]
    assert_allclose(first.search_direction, [1.0], atol=1e-12)
    assert_allclose(first.point, [1.0], atol=1e-12)
    assert_allclose(first.predicted_reduction, 1.5, atol=1e-12)
    assert_allclose(first.actual_reduction, 1.5, atol=1e-12)
    assert_allclose(first.agreement_ratio, 1.0, atol=1e-12)
    assert first.next_damping < first.damping
    assert not result.success


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_rank_deficient_residuals_have_finite_minimum_norm_steps(
    solver: LeastSquaresSolver,
) -> None:
    """Identical Jacobian columns preserve symmetry while solving x+y=2.

    Regression: Dependent Jacobian columns must not produce nonfinite or asymmetric minimum-norm
    steps.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Identical Jacobian columns make the residual depend only on x + y. Minimum-norm
    steps and symmetric damping preserve x = y, so the fit reaches (1, 1).
    """
    problem = LeastSquaresProblem(
        lambda points: points.sum(axis=1, keepdims=True) - 2.0,
        np.array([0.0, 0.0]),
        jacobian=lambda point: np.ones((1, 2)),
    )
    result = solver(problem)
    assert result.success
    assert_allclose(result.point, [1.0, 1.0], atol=1e-8)


def test_gauss_newton_backtracks_when_full_linearized_step_increases_cost() -> None:
    """Starting x²-1 at 0.1 requires shortening the linearized Newton step.

    Regression: A cost-increasing full Gauss-Newton step must backtrack and retain its rejected
    trial.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The linearized step for x**2 - 1 at x = 0.1 overshoots; shortening it can reduce the
    actual cost.
    """
    result = gauss_newton(
        LeastSquaresProblem(lambda points: points**2 - 1.0, np.array([0.1])),
        options=GaussNewtonOptions(max_iterations=1),
    )
    first = result.history[0]
    assert 0.0 < first.step_size < 1.0
    assert first.step_accepted
    assert first.objective_value < result.initial_objective_value
    assert first.line_search is not None
    # The search keeps the start record (step 0), then the rejected full step.
    assert first.line_search.iterations[0].step_size == 0.0
    assert first.line_search.iterations[1].step_size == 1.0
    assert first.line_search.iterations[1].objective > result.initial_objective_value
    assert_allclose(first.line_search.iterations[-1].objective, first.objective_value, atol=1e-12)
    assert_allclose(
        first.point, first.starting_point + first.step_size * first.search_direction, atol=1e-12
    )


def test_gauss_newton_rejected_search_does_not_claim_convergence() -> None:
    """A rejected full step with no permitted reductions preserves the start.

    Regression: A rejected residual search must not claim convergence or change the accepted
    iterate.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With no backtracks, the rejected full trial leaves the initial point as the last
    accepted design.
    """
    result = gauss_newton(
        LeastSquaresProblem(lambda points: points**2 - 1.0, np.array([0.1])),
        options=GaussNewtonOptions(max_backtracks=0),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success
    assert_allclose(result.point, [0.1], atol=1e-12)
    assert not result.history[0].step_accepted
    assert result.history[0].trial_objective > result.objective_value


def test_gauss_newton_non_descent_direction_falls_back_to_projected_gradient() -> None:
    """A truncated minimum-norm direction with g @ p = 0 takes the projected-gradient step.

    Regression: A truncated non-descent least-squares direction must fall back to the projected
    gradient.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The residual r = (x0, 1e-17 * x1 + 1e10) has the Jacobian diag(1, 1e-17). At x = 0 the
    minimum-norm solve truncates the singular value 1e-17, so p = 0 and g @ p = 0. The
    gradient g = (0, 1e-7) is nonzero. The solver uses -g instead of stopping. The cost
    change along -g is below the cost resolution. The Armijo inequality (the sufficient
    decrease test of the backtracking line search) therefore holds with an equal cost.
    """
    problem = LeastSquaresProblem(
        lambda points: np.column_stack((points[:, 0], 1e-17 * points[:, 1] + 1e10)),
        np.array([0.0, 0.0]),
        jacobian=lambda point: np.diag([1.0, 1e-17]),
    )
    result = gauss_newton(problem, options=GaussNewtonOptions(max_iterations=1))
    first = result.history[0]
    assert first.jacobian_rank == 1
    assert first.descent_fallback
    assert first.step_accepted
    assert_allclose(first.search_direction, [0.0, -1e-7], rtol=1e-12)
    assert result.status is OptimizationStatus.MAX_ITERATIONS


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_bounded_linear_fit_converges_on_the_bound_with_zero_projected_gradient(
    solver: LeastSquaresSolver,
) -> None:
    """The fit of x to observations 1 and 3 in [0, 1.5] ends on the upper bound 1.5.

    Regression: A bound-blocked descent direction must pass projected stationarity at a residual
    minimum.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The unconstrained minimizer 2 lies outside the box. At x = 1.5 the gradient J.T @ r =
    0.5 - 1.5 = -1. Its negative points out of the box, so the projected gradient is zero.
    """
    problem = LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
        jacobian=lambda point: np.ones((2, 1)),
        bounds=Bounds([0.0], [1.5]),
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    np.testing.assert_array_equal(result.point, [1.5])
    assert result.final_residuals is not None
    assert_allclose(result.final_residuals, [0.5, -1.5], atol=1e-12)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
@pytest.mark.parametrize("total", [0, 4])
def test_evaluation_budget_stops_at_the_last_accepted_design(
    solver: LeastSquaresSolver, total: int
) -> None:
    """A denied residual row ends the run with MAX_EVALUATIONS and keeps the last accepted
    design.

    Regression: Denied residual evaluations must preserve the last accepted design and truthful
    missing evidence.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.
    total : int
        Nonnegative total callback-row budget for the controlled optimization problem.
        Cases: ``0``, ``4``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A zero budget denies the initial evaluation: the result keeps the start with objective
    NaN and no residuals. For r = x - 2 from x = 0 with a numerical Jacobian, four rows
    admit the start, the two central-difference probes, and the first trial. The stencil
    reuses the known residual at x, and the first trial is accepted. The next Jacobian then
    does not fit.
    """
    observed_rows: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        """Record each callback row of the linear residual x - 2.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points - 2.0``.

        Notes
        -----
        Residual x - 2 is affine; numerical derivative probes and trial rows all contribute to
        the captured observed-row total.
        """
        observed_rows.append(points.shape[0])
        return points - 2.0

    problem = LeastSquaresProblem(
        residual, np.array([0.0]), evaluation_budget=EvaluationBudget(total=total)
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.counts.objective == sum(observed_rows) == total
    if total == 0:
        assert np.isnan(result.objective_value)
        assert result.final_residuals is None
        np.testing.assert_array_equal(result.point, [0.0])
    else:
        assert result.n_iterations == 1
        np.testing.assert_array_equal(result.point, result.history[-1].point)
        assert result.final_residuals is not None
        assert_allclose(result.final_residuals, result.point - 2.0, atol=1e-12)


def test_lm_rejection_preserves_iterate_and_increases_damping() -> None:
    """A poor residual model triggers rejected attempts before converging.

    Regression: Rejected damped trials must keep the iterate and increase damping.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A negative actual cost reduction rejects the trial; greater damping shortens later model
    steps.
    """
    result = levenberg_marquardt(
        LeastSquaresProblem(lambda points: points**2 - 1.0, np.array([0.1]))
    )
    first = result.history[0]
    assert not first.step_accepted
    assert_allclose(first.point, first.starting_point, atol=1e-12)
    assert first.actual_reduction < 0.0
    assert first.next_damping > first.damping
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-7)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_finite_difference_fit_converges_on_nonlinear_residuals(solver: LeastSquaresSolver) -> None:
    """Residual structure handles an exponential parameter fit without an analytic J.

    Regression: Numerical Jacobians must support nonlinear residual fits without analytic
    derivatives.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The two residuals vanish at x = log(2), because exp(x) = 2 and exp(2x) = 4.
    """
    problem = LeastSquaresProblem(
        lambda points: np.exp(points * np.array([1.0, 2.0])) - np.array([2.0, 4.0]),
        np.array([0.5]),
    )
    result = solver(problem)
    assert result.success
    assert_allclose(result.point, [np.log(2.0)], atol=1e-8)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_residual_count_includes_all_observed_numerical_probes(solver: LeastSquaresSolver) -> None:
    """Sample and batch counts include model evaluations used by numerical Jacobians.

    Regression: Residual work counts must include derivative probes and actual callback batches.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The solver loop also reports its own finite nonnegative elapsed time.

    Numerical differentiation evaluates extra residual rows, so iteration counts alone do
    not measure model work.
    """
    observed_rows: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        """Observe only user-visible callback traffic while computing a linear residual.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points - 2.0``.

        Notes
        -----
        Residual x - 2 has derivative one. The captured row log includes finite-difference
        probes as real model work.
        """
        observed_rows.append(points.shape[0])
        return points - 2.0

    result = solver(LeastSquaresProblem(residual, np.array([0.0])))
    assert result.counts.objective == sum(observed_rows)
    assert result.counts.objective_batches == len(observed_rows)
    assert result.counts.objective > result.n_iterations + 1
    assert result.counts.gradient > 0
    assert result.elapsed_seconds is not None
    assert 0.0 <= result.elapsed_seconds < np.inf


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_analytic_jacobian_count_matches_user_visible_callback_traffic(
    solver: LeastSquaresSolver,
) -> None:
    """Gradient counts include analytic Jacobian callback evaluations.

    Regression: Analytic Jacobian work counts must match derivative callback traffic.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each requested Jacobian is one gradient evaluation, independently of residual
    evaluations.
    """
    observed: list[FloatArray] = []

    def jacobian(point: FloatArray) -> FloatArray:
        """Observe derivative evaluations of one affine (linear terms plus a constant) residual.

        Parameters
        ----------
        point : FloatArray
            One finite design vector; its width matches the controlled numerical model.

        Returns
        -------
        FloatArray
            Numerical result ``np.ones((1, 1))``.

        Notes
        -----
        The scalar affine residual has constant derivative one; each callback appends an
        independent copy of its design to the local log.
        """
        observed.append(point.copy())
        return np.ones((1, 1))

    result = solver(LeastSquaresProblem(lambda points: points - 2.0, np.array([0.0]), jacobian))
    assert result.counts.gradient == len(observed)
    assert result.counts.objective >= result.n_iterations + 1


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        (gauss_newton, GaussNewtonOptions(max_iterations=0)),
        (levenberg_marquardt, LevenbergMarquardtOptions(max_iterations=0)),
    ],
)
def test_zero_iteration_budget_returns_initial_residuals(
    solver: LeastSquaresSolver, options: LeastSquaresOptions
) -> None:
    """A zero budget evaluates the start but performs no derivative or step.

    Regression: A zero iteration cap must return initial residuals without derivative work.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.
    options : LeastSquaresOptions
        Method options supplied by this parametrized case; the configured stop or budget is
        part of the expected behavior.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The initial cost is (1 + 9)/2 = 5; an iteration budget of zero allows no Jacobian or
    trial step.
    """
    result = solver(_linear_fit(), options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 0
    assert result.counts.gradient == 0
    assert_allclose(result.final_residuals, [-1.0, -3.0], atol=1e-12)
    # The cost is half the squared residual norm: (1 + 9) / 2 = 5.
    assert_allclose(result.objective_value, 5.0, atol=1e-12)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_stationary_start_returns_success_without_attempted_steps(
    solver: LeastSquaresSolver,
) -> None:
    """Stationarity can hold at a nonzero residual before any optimization step.

    Regression: Stationary nonzero residuals must allow success without a trial step.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A zero residual gradient can occur with inconsistent observations and a positive
    residual cost.
    """
    result = solver(
        LeastSquaresProblem(
            lambda points: points - np.array([1.0, 3.0]),
            np.array([2.0]),
            jacobian=lambda point: np.ones((2, 1)),
        )
    )
    assert result.success
    assert result.n_iterations == 0
    assert_allclose(result.objective_value, 1.0, atol=1e-12)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_histories_and_result_arrays_are_immutable_snapshots(solver: LeastSquaresSolver) -> None:
    """Neither user inputs nor array writes can alter recorded residual models.

    Regression: Caller mutation and direct writes must not revise saved residual or Jacobian
    evidence.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Independent read-only snapshots preserve the numerical model used by each completed
    attempt.
    """
    initial = np.array([0.1])
    problem = LeastSquaresProblem(lambda points: points**2 - 1.0, initial)
    result = solver(problem)
    initial[:] = 100.0
    assert_allclose(result.initial_point, [0.1], atol=1e-12)
    assert_allclose(result.history[0].starting_point, [0.1], atol=1e-12)
    for array in (result.final_residuals, result.history[0].residuals, result.history[0].jacobian):
        with pytest.raises(ValueError):
            array.flat[0] = 0.0


@pytest.mark.parametrize(
    ("solver", "options_type"),
    [(gauss_newton, GaussNewtonOptions), (levenberg_marquardt, LevenbergMarquardtOptions)],
)
def test_stop_callback_observes_every_attempt_with_sparse_retention(
    solver: LeastSquaresSolver, options_type: type[LeastSquaresOptions]
) -> None:
    """Callbacks see omitted iterations and the triggering attempt remains retained.

    Regression: Sparse history must not skip stop-callback delivery or lose the triggering record.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.
    options_type : type[LeastSquaresOptions]
        Least-squares options-record class supplied by the parametrized method.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Callback delivery follows completed attempts; retention stride only limits which
    observations stay saved.
    """
    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        """Request a fixed stop after the third completed attempt.

        Parameters
        ----------
        record : IterationRecord
            Current completed iteration record delivered to the stop callback.

        Returns
        -------
        bool
            True only at completed attempt three; every observed iteration enters the local log.

        Notes
        -----
        The predicate depends on completed attempt number, so sparse retention cannot suppress
        the third-attempt stop request.
        """
        seen.append(record.iteration)
        return record.iteration == 3

    result = solver(
        LeastSquaresProblem(lambda points: points**2 - 1.0, np.array([0.1])),
        options=options_type(history_stride=10, stop_callback=stop),
    )
    assert seen == [1, 2, 3]
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 3
    assert result.history[-1].iteration == 3


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        (gauss_newton, GaussNewtonOptions(step_tolerance=100.0)),
        (levenberg_marquardt, LevenbergMarquardtOptions(step_tolerance=100.0)),
    ],
)
def test_small_nonstationary_step_is_failure(
    solver: LeastSquaresSolver, options: LeastSquaresOptions
) -> None:
    """A permissive stagnation tolerance cannot turn a remaining gradient into success.

    Regression: A small displacement with a nonzero residual gradient must report stalled failure.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.
    options : LeastSquaresOptions
        Method options supplied by this parametrized case; the configured stop or budget is
        part of the expected behavior.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A small displacement does not establish stationarity when the residual gradient remains
    nonzero. The stop rule requests the stationarity test at the new design, which fails.
    """
    result = solver(
        LeastSquaresProblem(lambda points: points**2 - 1.0, np.array([2.0])), options=options
    )
    assert result.status is OptimizationStatus.STALLED
    assert not result.success
    assert result.n_iterations == 1


def test_stationarity_threshold_scales_with_the_initial_gradient() -> None:
    """The test ``|g| <= tolerance * max(1, |g0|)`` accepts |g| = 1 after g0 = -2.

    Regression: Stationarity tolerance must scale with the initial residual gradient.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    For r = x - 2 at x = 0, J = 1 and damping 1, the first damped step is 1. At x = 1 the
    gradient is -1. The tolerance 0.6 scaled by |g0| = 2 gives the threshold 1.2, so the run
    converges there; an absolute threshold of 0.6 would not.
    """
    problem = LeastSquaresProblem(
        lambda points: points - 2.0, np.array([0.0]), jacobian=lambda point: np.ones((1, 1))
    )
    result = levenberg_marquardt(
        problem,
        options=LevenbergMarquardtOptions(
            initial_damping=1.0, gradient_tolerance=0.6, max_iterations=2
        ),
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.n_iterations == 1
    assert_allclose(result.point, [1.0], atol=1e-12)


def test_scalar_adapter_preserves_sample_major_cost_and_problem_name() -> None:
    """Generic plotting receives the same half-squared residual objective.

    Regression: The scalar adapter must preserve half-squared residual cost and the problem name.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The costs for residuals -2 and one are two and one-half; absent bounds remain infinite.
    """
    problem = LeastSquaresProblem(lambda points: points - 2.0, np.array([0.0]), name="fit")
    adapter = problem.to_optimization_problem()
    assert_allclose(adapter.objective(np.array([[0.0], [3.0]])), [2.0, 0.5], atol=1e-12)
    assert np.all(np.isneginf(adapter.bounds.lower))
    assert np.all(np.isposinf(adapter.bounds.upper))
    assert adapter.name == problem.name


def test_residual_evaluator_validates_shape_and_finite_values() -> None:
    """Residual arrays must preserve sample rows and contain finite nonempty values.

    Regression: Residual evaluation must reject wrong row counts, empty widths, and nonfinite
    entries.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Every requested design needs at least one finite residual value with a consistent sample
    axis.
    """
    for callback in (
        lambda points: np.zeros((2, 1)),
        lambda points: np.empty((1, 0)),
        lambda points: np.array([[np.nan]]),
    ):
        problem = LeastSquaresProblem(callback, np.array([0.0]))
        with pytest.raises(ValueError, match="residual"):
            problem.evaluate_residuals([0.0])


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_residual_count_change_is_rejected_during_differentiation(
    solver: LeastSquaresSolver,
) -> None:
    """Reject numerical Jacobian probes whose residual width changes.

    Regression: Numerical differentiation must reject changing residual width.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A Jacobian requires the same residual components at every stencil point.
    """
    problem = LeastSquaresProblem(
        lambda points: np.zeros((1, 1 if points[0, 0] == 0.0 else 2)), np.array([0.0])
    )
    with pytest.raises(ValueError, match="residual"):
        solver(problem)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_residual_cost_overflow_is_rejected(solver: LeastSquaresSolver) -> None:
    """The half squared norm of the residual 1e300 overflows, so the start has no finite cost.

    Regression: Residual norm overflow must fail before accepting an infinite initial cost.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Squaring a residual of 1e300 exceeds float64 even though the residual itself is finite.
    """
    problem = LeastSquaresProblem(lambda points: np.full((len(points), 1), 1e300), np.array([0.0]))
    with pytest.raises(ValueError, match="residual cost"):
        solver(problem)


@pytest.mark.parametrize("jacobian", [lambda point: np.ones((1, 2)), lambda point: [[np.nan]]])
def test_invalid_analytic_jacobian_is_rejected(
    jacobian: Callable[[FloatArray], FloatArray | list[list[float]]],
) -> None:
    """Derivative dimension and finiteness are part of the residual rules.

    Regression: Analytic Jacobians must reject incorrect dimensions and nonfinite entries.

    Parameters
    ----------
    jacobian : Callable[[FloatArray], FloatArray | list[list[float]]]
        Analytic derivative callback with an intentionally invalid width or nonfinite entry.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The derivative matrix has one row per residual and one column per design variable.
    """
    problem = LeastSquaresProblem(lambda points: points, np.array([1.0]), jacobian)
    with pytest.raises(ValueError, match="jacobian"):
        gauss_newton(problem)


def test_numerical_residual_jacobian_matches_an_analytic_polynomial() -> None:
    """At (2, 3), the residuals (x**2, x*y) have the Jacobian rows (4, 0) and (3, 2).

    Regression: Numerical differentiation must recover the known polynomial Jacobian.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    At (2, 3), differentiating x**2 and x*y gives rows (4, 0) and (3, 2).
    """
    problem = LeastSquaresProblem(
        lambda points: np.column_stack((points[:, 0] ** 2, points[:, 0] * points[:, 1])),
        np.array([2.0, 3.0]),
    )
    result = gauss_newton(problem, options=GaussNewtonOptions(max_iterations=1))
    assert_allclose(result.history[0].jacobian, [[4.0, 0.0], [3.0, 2.0]], atol=1e-9)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_scalar_problems_require_explicit_residual_model(solver: LeastSquaresSolver) -> None:
    """Require an explicit residual problem for residual-based solvers.

    Regression: Residual solvers must reject scalar problems without an explicit residual model.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A scalar objective does not identify its residual decomposition or Jacobian.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    with pytest.raises(TypeError, match="LeastSquaresProblem"):
        solver(problem)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_finite_residual_gradient_overflow_reports_numerical_failure(
    solver: LeastSquaresSolver,
) -> None:
    """Finite residual and Jacobian callbacks can still overflow their product.

    Regression: Overflow in a finite Jacobian-residual product must return numerical failure.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The gradient J.T r overflows at the finite initial residual, while the initial half-
    squared cost remains two.
    """
    problem = LeastSquaresProblem(
        lambda points: 2.0 + 1e308 * points,
        np.array([0.0]),
        jacobian=lambda point: np.array([[1e308]]),
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success
    assert_allclose(result.objective_value, 2.0, atol=1e-12)


@pytest.mark.parametrize(
    ("options_type", "parameters", "token"),
    [
        (GaussNewtonOptions, {"max_backtracks": -1}, "max_backtracks"),
        (GaussNewtonOptions, {"step_contraction_factor": 1.0}, "step_contraction_factor"),
        (
            GaussNewtonOptions,
            {"sufficient_decrease_fraction": np.nan},
            "sufficient_decrease_fraction",
        ),
        (GaussNewtonOptions, {"gradient_tolerance": -1.0}, "gradient_tolerance"),
        (GaussNewtonOptions, {"jacobian_step": 0.0}, "jacobian_step"),
        (LevenbergMarquardtOptions, {"initial_damping": 0.0}, "initial_damping"),
        (LevenbergMarquardtOptions, {"maximum_damping": 1e-5}, "initial_damping"),
        (LevenbergMarquardtOptions, {"damping_increase": 1.0}, "damping_increase"),
        (LevenbergMarquardtOptions, {"damping_decrease": 1.0}, "damping_decrease"),
        (LevenbergMarquardtOptions, {"acceptance_threshold": 0.5}, "acceptance_threshold"),
    ],
)
def test_least_squares_options_reject_invalid_numerical_controls(
    options_type: type[LeastSquaresOptions], parameters: dict[str, float], token: str
) -> None:
    """Invalid line-search/damping/tolerance controls fail before callback evaluation.

    Regression: Invalid line-search, damping, and tolerance controls must fail before residual
    evaluation.

    Parameters
    ----------
    options_type : type[LeastSquaresOptions]
        Least-squares options-record class supplied by the parametrized method.
    parameters : dict[str, float]
        Invalid numerical option values supplied to the selected options-record class.
    token : str
        Expected diagnostic substring or regular expression identifying the invalid control.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Contraction and damping factors need their stated intervals; tolerances and derivative
    steps need valid finite signs.
    """
    with pytest.raises((TypeError, ValueError), match=token):
        options_type(**parameters)


@pytest.mark.parametrize(
    ("solver", "options_type"),
    [(gauss_newton, GaussNewtonOptions), (levenberg_marquardt, LevenbergMarquardtOptions)],
)
def test_batched_jacobian_probes_keep_the_fit_with_one_call_per_sweep(
    solver: LeastSquaresSolver, options_type: type[LeastSquaresOptions]
) -> None:
    """A batched finite-difference Jacobian keeps the fit and sends each sweep in one call.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Residual solver of the case.
    options_type : type[LeastSquaresOptions]
        Options record of that solver.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The exponential residuals vanish at x = (log(2), log(3)). The residual model treats its
    rows independently, so the batch form gives the same Jacobians and the same run. The row
    count stays the same, and each Jacobian sweep of four probes becomes one call.

    Regression: Prevent the batch switch from changing a residual fit or from leaving the
    Jacobian sweep with one probe per call.
    """
    observed_rows: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        """Record the rows of each call and evaluate two exponential residuals.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            Residuals ``exp(x) - (2, 3)``, shape (n_rows, 2).
        """
        observed_rows.append(points.shape[0])
        return np.exp(points) - np.array([2.0, 3.0])

    problem = LeastSquaresProblem(residual, np.array([0.2, 0.4]))
    one_probe = solver(problem, options=options_type())
    one_probe_calls = len(observed_rows)
    observed_rows.clear()
    batched = solver(problem, options=options_type(batch_derivative_probes=True))
    assert one_probe.success and batched.success
    assert_allclose(batched.point, np.log([2.0, 3.0]), atol=1e-8)
    assert np.array_equal(batched.point, one_probe.point)
    assert batched.counts.objective == one_probe.counts.objective == sum(observed_rows)
    assert batched.counts.objective_batches == len(observed_rows) < one_probe_calls
    assert 4 in observed_rows


def test_spectral_lm_steps_solve_the_augmented_model_of_every_trial() -> None:
    """Closed-form damped steps equal the augmented least-squares steps of the default.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The Rosenbrock residuals ``(10 (x1 - x0**2), 1 - x0)`` from (-1.2, 1) reject several trials,
    so several trials share one linearization. The spectral form
    ``V diag(s / (s**2 + damping)) U.T (-r)`` minimizes the same model as ``lstsq`` on
    ``[J; sqrt(damping) I]``, so each trial step agrees to rounding. A rank-one Jacobian with
    identical columns gives the symmetric minimum-norm step in both forms.

    Regression: Prevent the spectral option from changing the damped step, the reuse of one
    decomposition after a rejection, or the minimum-norm rule of rank-deficient Jacobians.
    """
    problem = LeastSquaresProblem(
        lambda x: np.column_stack((10.0 * (x[:, 1] - x[:, 0] ** 2), 1.0 - x[:, 0])),
        np.array([-1.2, 1.0]),
    )
    options = LevenbergMarquardtOptions()
    default = levenberg_marquardt(problem, options=options)
    spectral = levenberg_marquardt(problem, options=replace(options, spectral_steps=True))
    assert default.success and spectral.success
    assert any(not record.step_accepted for record in default.history)
    assert len(default.history) == len(spectral.history)
    for left, right in zip(default.history, spectral.history, strict=True):
        assert_allclose(right.search_direction, left.search_direction, rtol=1e-9, atol=1e-12)
        assert left.step_accepted == right.step_accepted
    rank_one = LeastSquaresProblem(
        lambda points: points.sum(axis=1, keepdims=True) - 2.0,
        np.array([0.0, 0.0]),
        jacobian=lambda point: np.ones((1, 2)),
    )
    result = levenberg_marquardt(rank_one, options=LevenbergMarquardtOptions(spectral_steps=True))
    assert result.success
    assert_allclose(result.point, [1.0, 1.0], atol=1e-8)


@pytest.mark.parametrize(
    ("solver", "options_type"),
    [(gauss_newton, GaussNewtonOptions), (levenberg_marquardt, LevenbergMarquardtOptions)],
)
def test_residual_retain_derivatives_drops_only_the_record_matrices(
    solver: LeastSquaresSolver, options_type: type[LeastSquaresOptions]
) -> None:
    """The residual retention switch changes the records, not the fit.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Residual solver of the case.
    options_type : type[LeastSquaresOptions]
        Options record of that solver.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The Rosenbrock residuals from (-1.2, 1) need several attempts. Retention decides only what
    the records copy, so the fit, the counts, and the status agree, and each record keeps its
    residuals but empty Jacobian, gradient, and step arrays.

    Regression: Prevent the retention switch from changing a residual fit or from copying the
    Jacobian into every attempt record.
    """
    problem = LeastSquaresProblem(
        lambda x: np.column_stack((10.0 * (x[:, 1] - x[:, 0] ** 2), 1.0 - x[:, 0])),
        np.array([-1.2, 1.0]),
    )
    full = solver(problem, options=options_type())
    lean = solver(problem, options=options_type(retain_derivatives=False))
    assert full.status is lean.status
    assert np.array_equal(full.point, lean.point)
    assert full.counts == lean.counts
    for full_record, lean_record in zip(full.history, lean.history, strict=True):
        assert np.array_equal(full_record.residuals, lean_record.residuals)
        assert lean_record.jacobian.shape == (0, 0)
        assert lean_record.gradient.size == lean_record.search_direction.size == 0


def _scaled_offset_residuals() -> LeastSquaresProblem:
    """Return the residuals ``[x0 - 1, 2 (x1 + 1)]`` without bounds, from the origin.

    This function takes no arguments.

    Returns
    -------
    LeastSquaresProblem
        Linear residual problem with the zero-residual solution ``(1, -1)``.
    """
    return LeastSquaresProblem(
        residual=lambda x: np.column_stack((x[:, 0] - 1.0, 2.0 * (x[:, 1] + 1.0))),
        initial_design=[0.0, 0.0],
    )


@pytest.mark.parametrize(
    ("solver", "options_type"),
    [(gauss_newton, GaussNewtonOptions), (levenberg_marquardt, LevenbergMarquardtOptions)],
)
def test_least_squares_gradient_norm_is_unavailable_after_an_unlinearized_move(
    solver: LeastSquaresSolver,
    options_type: type[GaussNewtonOptions] | type[LevenbergMarquardtOptions],
) -> None:
    """The final gradient norm belongs to the returned design or is unavailable.

    Parameters
    ----------
    solver : LeastSquaresSolver
        Gauss-Newton or Levenberg-Marquardt.
    options_type : type[GaussNewtonOptions] | type[LevenbergMarquardtOptions]
        Options record of ``solver``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A converged run tested the projected gradient of ``J.T @ r`` at its returned design, so the
    norm is known. One permitted iteration with ``gradient_tolerance=0`` accepts a moving step
    and ends with MAX_ITERATIONS without a new Jacobian, so the norm of the new design is
    unknown.

    Regression: a stale least-squares norm.
    """
    problem = _scaled_offset_residuals()
    converged = solver(problem)
    assert converged.status is OptimizationStatus.CONVERGED
    assert converged.gradient_norm is not None
    moved = solver(problem, options=options_type(max_iterations=1, gradient_tolerance=0.0))
    assert moved.status is OptimizationStatus.MAX_ITERATIONS
    assert not np.array_equal(moved.point, problem.initial_design)
    assert moved.gradient_norm is None


def test_levenberg_marquardt_reports_the_damping_of_the_next_trial() -> None:
    """The Levenberg-Marquardt result keeps the next damping independent of history and stops.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    ``final_damping`` is ``next_damping`` of the last completed trial, or ``initial_damping``
    when no trial completed (``max_iterations=0``). A one-record history gives the same value.
    The first trial on the linear residuals agrees well with its model, so it halves the damping;
    a stop request after that trial reports the halved damping, not the damping that generated
    the trial.

    Regression: the damping exists only in records, or a stop reports the old damping.
    """
    problem = _scaled_offset_residuals()
    full = levenberg_marquardt(problem)
    assert full.final_damping == full.history[-1].next_damping
    initial = levenberg_marquardt(problem, options=LevenbergMarquardtOptions(max_iterations=0))
    assert initial.final_damping == LevenbergMarquardtOptions().initial_damping
    short = levenberg_marquardt(problem, options=LevenbergMarquardtOptions(history_limit=1))
    assert short.final_damping == full.final_damping
    stopped = levenberg_marquardt(
        problem, options=LevenbergMarquardtOptions(stop_callback=lambda _: True)
    )
    assert stopped.status is OptimizationStatus.STOPPED
    assert stopped.final_damping == stopped.history[0].next_damping
    assert stopped.final_damping != stopped.history[0].damping
