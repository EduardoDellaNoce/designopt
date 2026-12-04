# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Gauss-Newton and Levenberg-Marquardt fits, steps, statuses, counts, and records."""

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
    """Fit x to observations 1 and 3; the minimizer 2 has the irreducible cost 1."""
    return LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
        jacobian=lambda point: np.ones((2, 1)),
    )


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_linear_fit_reaches_nonzero_residual_stationary_solution(
    solver: LeastSquaresSolver,
) -> None:
    """Both methods converge to the mean 2 although the residuals (1, -1) do not vanish."""
    result = solver(_linear_fit())
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-8)
    assert_allclose(result.final_residuals, [1.0, -1.0], atol=1e-8)
    # Half the squared residual norm: (1 + 1) / 2 = 1.
    assert_allclose(result.objective_value, 1.0, atol=1e-12)
    assert np.all(np.diff(result.objective_history) <= 1e-12)


def test_gauss_newton_linear_step_is_minimum_norm_solution() -> None:
    """Gauss-Newton reaches the minimum of affine residuals with one exact full step."""
    # The linearized model is exact for affine residuals.
    # The second permitted pass only tests stationarity.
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
    """The first damped step for J=1, r=-2, damping=1 is 1, with both reductions 1.5."""
    problem = LeastSquaresProblem(
        lambda points: points - 2.0, np.array([0.0]), jacobian=lambda point: np.ones((1, 1))
    )
    result = levenberg_marquardt(
        problem, options=LevenbergMarquardtOptions(initial_damping=1.0, max_iterations=1)
    )
    first = result.history[0]
    # The step is -J r / (J**2 + damping) = 2 / 2 = 1.
    # The cost r**2 / 2 falls from 2 to 0.5; the linear model predicts the same 1.5.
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
    """Identical Jacobian columns give finite minimum-norm steps to (1, 1) on x + y = 2."""
    problem = LeastSquaresProblem(
        lambda points: points.sum(axis=1, keepdims=True) - 2.0,
        np.array([0.0, 0.0]),
        jacobian=lambda point: np.ones((1, 2)),
    )
    result = solver(problem)
    assert result.success
    # Minimum-norm steps and symmetric damping keep x = y.
    assert_allclose(result.point, [1.0, 1.0], atol=1e-8)


def test_gauss_newton_backtracks_when_full_linearized_step_increases_cost() -> None:
    """A cost-increasing full Gauss-Newton step backtracks and keeps the rejected trial."""
    # The linearized step for x**2 - 1 at x = 0.1 overshoots the root.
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
    """A rejected full step without backtracks keeps the start and does not claim convergence."""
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
    """A truncated non-descent Gauss-Newton direction falls back to the projected gradient."""
    # J = diag(1, 1e-17). At x = 0 the minimum-norm solve truncates 1e-17, so p = 0 and
    # g @ p = 0, while g = (0, 1e-7). The cost change along -g is below the cost
    # resolution, so the Armijo test holds with an equal cost.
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
    """A fit blocked by the upper bound 1.5 converges there with a zero projected gradient."""
    problem = LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
        jacobian=lambda point: np.ones((2, 1)),
        bounds=Bounds([0.0], [1.5]),
    )
    result = solver(problem)
    # At x = 1.5, J.T @ r = 0.5 - 1.5 = -1; its negative points out of the box.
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
    """A denied residual row stops with MAX_EVALUATIONS at the last accepted design."""
    observed_rows: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        """Record the row count of each call and return the residual x - 2."""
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
        # A zero budget denies the start evaluation.
        assert np.isnan(result.objective_value)
        assert result.final_residuals is None
        np.testing.assert_array_equal(result.point, [0.0])
    else:
        # Four rows admit the start, two central-difference probes, and the accepted trial.
        # The stencil reuses the residual at x. The next Jacobian does not fit.
        assert result.n_iterations == 1
        np.testing.assert_array_equal(result.point, result.history[-1].point)
        assert result.final_residuals is not None
        assert_allclose(result.final_residuals, result.point - 2.0, atol=1e-12)


def test_lm_rejection_preserves_iterate_and_increases_damping() -> None:
    """A rejected damped trial keeps the iterate and increases the damping before convergence."""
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
    """Numerical Jacobians fit exponential residuals that vanish at x = log(2)."""
    problem = LeastSquaresProblem(
        lambda points: np.exp(points * np.array([1.0, 2.0])) - np.array([2.0, 4.0]),
        np.array([0.5]),
    )
    result = solver(problem)
    assert result.success
    assert_allclose(result.point, [np.log(2.0)], atol=1e-8)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_residual_count_includes_all_observed_numerical_probes(solver: LeastSquaresSolver) -> None:
    """Residual row and batch counts include numerical Jacobian probes; elapsed time is finite."""
    observed_rows: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        """Record the row count of each call and return the residual x - 2."""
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
    """Gradient counts equal the number of analytic Jacobian callback calls."""
    observed: list[FloatArray] = []

    def jacobian(point: FloatArray) -> FloatArray:
        """Record each call and return the constant derivative 1."""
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
    """A zero iteration cap returns the initial residuals without derivative work or a step."""
    result = solver(_linear_fit(), options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 0
    assert result.counts.gradient == 0
    # An iteration cap of zero allows no Jacobian or trial step.
    assert_allclose(result.final_residuals, [-1.0, -3.0], atol=1e-12)
    # The cost is half the squared residual norm: (1 + 9) / 2 = 5.
    assert_allclose(result.objective_value, 5.0, atol=1e-12)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_stationary_start_returns_success_without_attempted_steps(
    solver: LeastSquaresSolver,
) -> None:
    """A stationary start with nonzero residuals succeeds without a trial step."""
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
    """Caller mutation and direct writes cannot change saved residual or Jacobian records."""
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
    """Sparse history still sends every attempt to the stop callback and keeps the stop record."""
    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        """Record each attempt and request a stop after attempt 3."""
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
    """A small step with a nonzero residual gradient reports STALLED, not success."""
    result = solver(
        LeastSquaresProblem(lambda points: points**2 - 1.0, np.array([2.0])), options=options
    )
    assert result.status is OptimizationStatus.STALLED
    assert not result.success
    assert result.n_iterations == 1


def test_stationarity_threshold_scales_with_the_initial_gradient() -> None:
    """The stationarity tolerance scales with the initial gradient norm."""
    # From x = 0 (g0 = -2) the first damped step reaches x = 1 with g = -1.
    # The threshold 0.6 * 2 = 1.2 accepts it; an absolute threshold 0.6 would not.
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
    """The scalar adapter keeps the half-squared residual cost and the problem name."""
    problem = LeastSquaresProblem(lambda points: points - 2.0, np.array([0.0]), name="fit")
    adapter = problem.to_optimization_problem()
    # The residuals -2 and 1 give the costs 2 and 0.5.
    assert_allclose(adapter.objective(np.array([[0.0], [3.0]])), [2.0, 0.5], atol=1e-12)
    assert np.all(np.isneginf(adapter.bounds.lower))
    assert np.all(np.isposinf(adapter.bounds.upper))
    assert adapter.name == problem.name


def test_residual_evaluator_validates_shape_and_finite_values() -> None:
    """Residual evaluation rejects wrong row counts, empty widths, and nonfinite entries."""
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
    """Numerical differentiation rejects a residual width that changes between probes."""
    problem = LeastSquaresProblem(
        lambda points: np.zeros((1, 1 if points[0, 0] == 0.0 else 2)), np.array([0.0])
    )
    with pytest.raises(ValueError, match="residual"):
        solver(problem)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_residual_cost_overflow_is_rejected(solver: LeastSquaresSolver) -> None:
    """A finite residual of 1e300 whose cost overflows is rejected at the start."""
    problem = LeastSquaresProblem(lambda points: np.full((len(points), 1), 1e300), np.array([0.0]))
    with pytest.raises(ValueError, match="residual cost"):
        solver(problem)


@pytest.mark.parametrize("jacobian", [lambda point: np.ones((1, 2)), lambda point: [[np.nan]]])
def test_invalid_analytic_jacobian_is_rejected(
    jacobian: Callable[[FloatArray], FloatArray | list[list[float]]],
) -> None:
    """Analytic Jacobians with a wrong shape or nonfinite entries are rejected."""
    problem = LeastSquaresProblem(lambda points: points, np.array([1.0]), jacobian)
    with pytest.raises(ValueError, match="jacobian"):
        gauss_newton(problem)


def test_numerical_residual_jacobian_matches_an_analytic_polynomial() -> None:
    """The numerical Jacobian of (x**2, x*y) at (2, 3) has the rows (4, 0) and (3, 2)."""
    problem = LeastSquaresProblem(
        lambda points: np.column_stack((points[:, 0] ** 2, points[:, 0] * points[:, 1])),
        np.array([2.0, 3.0]),
    )
    result = gauss_newton(problem, options=GaussNewtonOptions(max_iterations=1))
    assert_allclose(result.history[0].jacobian, [[4.0, 0.0], [3.0, 2.0]], atol=1e-9)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_scalar_problems_require_explicit_residual_model(solver: LeastSquaresSolver) -> None:
    """Residual solvers reject a scalar problem without an explicit residual model."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    with pytest.raises(TypeError, match="LeastSquaresProblem"):
        solver(problem)


@pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])
def test_finite_residual_gradient_overflow_reports_numerical_failure(
    solver: LeastSquaresSolver,
) -> None:
    """Overflow of J.T @ r from finite callbacks returns NUMERICAL_ERROR with the start cost."""
    problem = LeastSquaresProblem(
        lambda points: 2.0 + 1e308 * points,
        np.array([0.0]),
        jacobian=lambda point: np.array([[1e308]]),
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success
    # The start residual 2 gives the finite cost 2, but J.T @ r = 2e308 overflows.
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
    """Invalid line-search, damping, and tolerance controls fail at options construction."""
    with pytest.raises((TypeError, ValueError), match=token):
        options_type(**parameters)


@pytest.mark.parametrize(
    ("solver", "options_type"),
    [(gauss_newton, GaussNewtonOptions), (levenberg_marquardt, LevenbergMarquardtOptions)],
)
def test_batched_jacobian_probes_keep_the_fit_with_one_call_per_sweep(
    solver: LeastSquaresSolver, options_type: type[LeastSquaresOptions]
) -> None:
    """Batched Jacobian probes keep the residual fit and send each probe sweep in one call."""
    observed_rows: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        """Record the row count of each call and return exp(x) - (2, 3)."""
        observed_rows.append(points.shape[0])
        return np.exp(points) - np.array([2.0, 3.0])

    # The residuals vanish at (log 2, log 3) and treat rows independently,
    # so the batch form gives the same Jacobians and the same run.
    problem = LeastSquaresProblem(residual, np.array([0.2, 0.4]))
    one_probe = solver(problem, options=options_type())
    one_probe_calls = len(observed_rows)
    observed_rows.clear()
    batched = solver(problem, options=options_type(evaluation_batch_size=None))
    assert one_probe.success and batched.success
    assert_allclose(batched.point, np.log([2.0, 3.0]), atol=1e-8)
    assert np.array_equal(batched.point, one_probe.point)
    assert batched.counts.objective == one_probe.counts.objective == sum(observed_rows)
    assert batched.counts.objective_batches == len(observed_rows) < one_probe_calls
    # Central differences in two variables send a sweep of four probes.
    assert 4 in observed_rows


def test_spectral_lm_steps_solve_the_augmented_model_of_every_trial() -> None:
    """Spectral damped steps equal the augmented least-squares steps of every trial."""
    problem = LeastSquaresProblem(
        lambda x: np.column_stack((10.0 * (x[:, 1] - x[:, 0] ** 2), 1.0 - x[:, 0])),
        np.array([-1.2, 1.0]),
    )
    # From (-1.2, 1) several rejected trials share one linearization.
    # V diag(s / (s**2 + damping)) U.T (-r) minimizes the same model as lstsq
    # on [J; sqrt(damping) I], so each trial step agrees to rounding.
    options = LevenbergMarquardtOptions()
    default = levenberg_marquardt(problem, options=options)
    spectral = levenberg_marquardt(problem, options=replace(options, spectral_steps=True))
    assert default.success and spectral.success
    assert any(not record.step_accepted for record in default.history)
    assert len(default.history) == len(spectral.history)
    for left, right in zip(default.history, spectral.history, strict=True):
        assert_allclose(right.search_direction, left.search_direction, rtol=1e-9, atol=1e-12)
        assert left.step_accepted == right.step_accepted
    # Identical Jacobian columns give the symmetric minimum-norm step in both forms.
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
    """Dropping derivative records empties their matrices but keeps the fit, counts, and status."""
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
    """Return the residuals (x0 - 1, 2 (x1 + 1)) from the origin; they vanish at (1, -1)."""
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
    """The final gradient norm is None after an accepted step without a new Jacobian."""
    problem = _scaled_offset_residuals()
    converged = solver(problem)
    assert converged.status is OptimizationStatus.CONVERGED
    assert converged.gradient_norm is not None
    # One accepted step ends at MAX_ITERATIONS without a Jacobian at the new design.
    moved = solver(problem, options=options_type(max_iterations=1, gradient_tolerance=0.0))
    assert moved.status is OptimizationStatus.MAX_ITERATIONS
    assert not np.array_equal(moved.point, problem.initial_design)
    assert moved.gradient_norm is None


def test_levenberg_marquardt_reports_the_damping_of_the_next_trial() -> None:
    """final_damping is the damping of the next trial, independent of history and stops."""
    problem = _scaled_offset_residuals()
    full = levenberg_marquardt(problem)
    assert full.final_damping == full.history[-1].next_damping
    initial = levenberg_marquardt(problem, options=LevenbergMarquardtOptions(max_iterations=0))
    assert initial.final_damping == LevenbergMarquardtOptions().initial_damping
    short = levenberg_marquardt(problem, options=LevenbergMarquardtOptions(history_limit=1))
    assert short.final_damping == full.final_damping
    # The first trial agrees well with its model, so it halves the damping before the stop.
    stopped = levenberg_marquardt(
        problem, options=LevenbergMarquardtOptions(stop_callback=lambda _: True)
    )
    assert stopped.status is OptimizationStatus.STOPPED
    assert stopped.final_damping == stopped.history[0].next_damping
    assert stopped.final_damping != stopped.history[0].damping
