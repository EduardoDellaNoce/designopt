# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the SciPy minimize and differential evolution adapters.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import (
    ScipyDifferentialEvolutionOptions,
    ScipyMinimizeOptions,
    scipy_differential_evolution,
    scipy_minimize,
)
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.methods.constrained import StationarityOptions
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import OptimizationResult, OptimizationStatus
from designoptpy.point.workflow_logging import ConstraintLogger


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return the squared distance to (0.25, -0.5) on [-2, 2]**2, started at ``initial``."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def test_scipy_adapters_share_the_base_result_contract() -> None:
    """Local and global SciPy adapters reach the bowl minimum and report backend row counts."""

    local = scipy_minimize(
        _shifted_bowl(), options=ScipyMinimizeOptions(scipy_options={"maxiter": 30})
    )
    global_result = scipy_differential_evolution(
        _shifted_bowl(),
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(60),
            scipy_options={"maxiter": 2, "popsize": 4, "polish": False},
        ),
    )
    assert local.objective_value < local.initial_objective_value
    assert local.success
    assert np.isfinite(global_result.objective_value)
    # Without constraints or polishing, SciPy evaluates every row that it counts in nfev.
    # The adapter adds one row for the initial objective value.
    assert global_result.counts.objective == global_result.backend_result.nfev + 1
    assert_allclose(local.point, [0.25, -0.5], atol=1e-5)
    assert local.objective_value < 1e-9
    assert global_result.problem.bounds.contains(global_result.point)[0]
    assert global_result.objective_value == pytest.approx(
        float(np.sum((global_result.point - [0.25, -0.5]) ** 2)), abs=5e-11
    )


def test_scipy_history_costs_no_objective_rows_beyond_scipy_work() -> None:
    """With history retained, objective rows equal SciPy nfev plus the initial-value row."""
    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and return the bowl (x - 0.3)**2 + (y - 0.4)**2."""
        nonlocal rows
        rows += len(points)
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    problem = OptimizationProblem(objective, [[0.9, 0.9]], Bounds([0.0, 0.0], [1.0, 1.0]))
    # L-BFGS-B passes (x, fun) to its callback, so a history record needs no new objective
    # call. The stationarity check evaluates its own gradient rows, so it is off here.
    result = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(method="L-BFGS-B", stationarity=None),
    )
    assert result.history
    assert rows == result.counts.objective == result.backend_result.nfev + 1
    for record in result.history:
        assert record.objective_value == pytest.approx(
            (record.point[0] - 0.3) ** 2 + (record.point[1] - 0.4) ** 2, abs=1e-15
        )


def test_trust_constr_records_its_callback_iterations() -> None:
    """Trust-constr callbacks give the adapter actual iteration records."""
    result = scipy_minimize(
        OptimizationProblem(lambda x: (x[:, 0] - 0.5) ** 2, [[0.2]], Bounds([0.0], [1.0])),
        options=ScipyMinimizeOptions(method="trust-constr"),
    )
    assert result.success
    assert result.objective_value < 1e-8
    assert result.history


@pytest.mark.parametrize(
    ("method", "scipy_options", "status"),
    [
        ("SLSQP", {"maxiter": 1}, OptimizationStatus.MAX_ITERATIONS),
        ("Nelder-Mead", {"maxfev": 5}, OptimizationStatus.MAX_EVALUATIONS),
        ("L-BFGS-B", {"maxfun": 2}, OptimizationStatus.MAX_EVALUATIONS),
        # SciPy tests the L-BFGS-B iteration limit first when both limits are reached.
        ("L-BFGS-B", {"maxiter": 1, "maxfun": 1}, OptimizationStatus.MAX_ITERATIONS),
    ],
)
def test_scipy_work_limits_report_budget_statuses(
    method: str, scipy_options: dict[str, int], status: OptimizationStatus
) -> None:
    """A deliberately exhausted local SciPy solve reports the limit that stopped it."""
    # Every limit stops the run before the bowl minimum (0.7, 0.7).
    problem = OptimizationProblem(
        lambda x: np.sum((x - 0.7) ** 2, axis=1), [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])
    )
    result = scipy_minimize(
        problem, options=ScipyMinimizeOptions(method=method, scipy_options=scipy_options)
    )
    assert not result.success
    assert result.status is status
    assert result.budget_exhausted


@pytest.mark.parametrize("combined", [False, True])
def test_scipy_constraint_jacobians_cover_linear_and_nonlinear_rows(combined: bool) -> None:
    """Analytic derivatives avoid residual probes during the solve and stationarity check."""
    calls: list[str] = []

    def inequality(point: FloatArray) -> FloatArray:
        """Return the normal of x >= 0.75."""
        assert point.shape == (2,)
        calls.append("inequality")
        return np.array([[-1.0, 0.0]])

    def equality(point: FloatArray) -> FloatArray:
        """Return the normal of y = x squared."""
        calls.append("equality")
        return np.array([[-2.0 * point[0], 1.0]])

    source = (
        NonlinearConstraints(
            combined=lambda x: (0.75 - x[:, 0], x[:, 1] - x[:, 0] ** 2),
            combined_jacobian=lambda x: (inequality(x), equality(x)),
        )
        if combined
        else NonlinearConstraints(
            inequality=lambda x: 0.75 - x[:, 0],
            equality=lambda x: x[:, 1] - x[:, 0] ** 2,
            inequality_jacobian=inequality,
            equality_jacobian=equality,
        )
    )
    logger = ConstraintLogger(source)
    problem = replace(
        _shifted_bowl([[1.0, 1.0]]),
        constraints=logger.logged_constraints,
        linear_constraints=LinearConstraints(2, np.array([[0.0, 1.0]]), np.array([1.5])),
    )
    options = ScipyMinimizeOptions(gradient=lambda x: 2 * (x - [0.25, -0.5]))
    result = scipy_minimize(problem, options=options)
    assert result.success
    assert_allclose(result.point, [0.75, 0.75**2], atol=1e-7)
    assert calls.count("inequality") and calls.count("equality")
    assert result.counts.constraint_jacobians == (len(calls) // 2 if combined else len(calls))
    assert result.counts.constraints == logger.history.number_of_evaluations
    assert result.counts.constraints <= source.callback_count * result.counts.objective


def test_scipy_jacobian_calls_survive_an_evaluation_budget_stop() -> None:
    """A denied residual row must preserve the count of completed analytic calls."""
    calls: list[FloatArray] = []

    def jacobian(point: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Differentiate the disk constraint and supply an empty equality block."""
        calls.append(point)
        return 2 * point[None, :], np.empty((0, 2))

    source = NonlinearConstraints(
        combined=lambda x: (np.sum(x**2, axis=1) - 1, np.empty((len(x), 0))),
        combined_jacobian=jacobian,
    )
    problem = replace(
        _shifted_bowl(), constraints=source, evaluation_budget=EvaluationBudget(total=5)
    )
    result = scipy_minimize(problem, options=ScipyMinimizeOptions(method="trust-constr"))
    assert result.budget_exhausted
    assert result.counts.constraint_jacobians == len(calls) > 0
    assert result.counts.objective + result.counts.constraints == 5


@pytest.mark.parametrize("invalid", [np.zeros(2), np.array([[1.0, np.inf]]), np.array([[1j, 0]])])
def test_scipy_constraint_jacobian_requires_a_finite_real_matrix(invalid: ArrayLike) -> None:
    """Reject invalid Jacobians before SciPy can cast or broadcast a derivative."""
    source = NonlinearConstraints(
        inequality=lambda x: x[:, 0], inequality_jacobian=lambda x: invalid
    )
    with pytest.raises(ValueError, match="inequality_jacobian"):
        scipy_minimize(replace(_shifted_bowl(), constraints=source))


def test_scipy_constraint_groups_run_only_their_own_callback() -> None:
    """Separate constraint callbacks run only for their own SciPy constraint group."""
    rows = {"inequality": 0, "equality": 0, "combined": 0}

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows and return the residual x + y - 0.6."""
        rows["inequality"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6

    def equality(points: FloatArray) -> FloatArray:
        """Count rows and return the residual x - 0.3."""
        rows["equality"] += len(points)
        return points[:, :1] - 0.3

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count rows and return both residual groups in one call."""
        rows["combined"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6, points[:, :1] - 0.3

    def bowl(points: FloatArray) -> FloatArray:
        """Return the squared distance to (0.3, 0.4)."""
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    # The stationarity check after a SciPy success queries every source together, so it is off.
    unchecked = ScipyMinimizeOptions(stationarity=None, reuse_constraint_residuals=False)
    separate = scipy_minimize(
        OptimizationProblem(
            bowl,
            [[0.9, 0.9]],
            bounds,
            NonlinearConstraints(inequality=inequality, equality=equality),
        ),
        options=unchecked,
    )
    together = scipy_minimize(
        OptimizationProblem(bowl, [[0.9, 0.9]], bounds, NonlinearConstraints(combined=combined)),
        options=unchecked,
    )
    # The constrained minimum is (0.3, 0.3). Each group request runs one callback in both
    # runs. Only the width probe and the final feasibility check run both separate
    # callbacks, so the separate rows exceed the combined rows by two. A request that also
    # ran the other group would double the separate rows instead.
    assert_allclose(separate.point, [0.3, 0.3], atol=1e-6)
    np.testing.assert_array_equal(separate.point, together.point)
    assert rows["inequality"] + rows["equality"] == rows["combined"] + 2
    assert separate.counts.constraints == rows["inequality"] + rows["equality"]


def test_scipy_reuses_the_residuals_of_a_recently_evaluated_design() -> None:
    """With residual reuse on, a combined constraint callback runs once per SciPy design."""
    received: list[bytes] = []

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Record each design and return the residuals x + y - 0.6 and x - 0.3."""
        received.extend(row.tobytes() for row in points)
        return points[:, :1] + points[:, 1:2] - 0.6, points[:, :1] - 0.3

    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2,
        [[0.9, 0.9]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(combined=combined),
    )
    reused = scipy_minimize(problem)
    reused_designs = list(received)
    received.clear()
    fresh = scipy_minimize(problem, options=ScipyMinimizeOptions(reuse_constraint_residuals=False))
    assert reused.status is fresh.status is OptimizationStatus.CONVERGED
    np.testing.assert_array_equal(reused.point, fresh.point)
    assert reused.counts.constraints == len(reused_designs)
    assert fresh.counts.constraints == len(received)
    # SLSQP requests both groups of each design in two calls. Only the final feasibility
    # check queries the returned design again.
    assert len(reused_designs) - len(set(reused_designs)) <= 1
    assert len(received) > len(reused_designs)


def test_scipy_reports_actual_analytic_derivative_work() -> None:
    """Gradient and Hessian counts match the observed calls to the analytic functions."""
    calls = {"gradient": 0, "hessian": 0}

    def gradient(point: FloatArray) -> FloatArray:
        """Count calls and return the gradient 2*x of x**2."""
        calls["gradient"] += 1
        return 2.0 * point

    def hessian(point: FloatArray) -> FloatArray:
        """Count calls and return the Hessian [[2]] of x**2."""
        calls["hessian"] += 1
        return np.array([[2.0]])

    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2, [[0.8]], Bounds([-np.inf], [np.inf])
    )
    result = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(method="trust-exact", gradient=gradient, hessian=hessian),
    )
    assert result.success
    assert result.counts.gradient == calls["gradient"] > 0
    assert result.counts.hessian == calls["hessian"] > 0


def test_scipy_analytic_derivatives_and_native_diagnostics_survive_normalization() -> None:
    """Analytic gradients reach the known minimum with or without the kept backend result."""
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.4) ** 2, [[0.8]], Bounds([0.0], [1.0]))

    def gradient(point: FloatArray) -> FloatArray:
        """Return the gradient 2*(x - 0.4) and assert that the query lies in [0, 1]."""
        assert np.all(point >= 0.0) and np.all(point <= 1.0)
        return 2.0 * (point - 0.4)

    kept = scipy_minimize(problem, options=ScipyMinimizeOptions(gradient=gradient))
    compact = scipy_minimize(
        problem, options=ScipyMinimizeOptions(gradient=gradient, retain_backend_result=False)
    )
    assert kept.success and compact.success
    np.testing.assert_allclose(kept.point, [0.4], atol=1e-8)
    np.testing.assert_allclose(compact.point, kept.point, atol=1e-8)
    assert kept.backend_result is not None
    assert compact.backend_result is None


def test_scipy_preflight_rejects_bounds_ignoring_method_before_callback() -> None:
    """A bound-ignoring SciPy method is rejected before any model evaluation."""
    calls = []
    # The minimum x = 3 lies outside [0, 1], and Broyden-Fletcher-Goldfarb-Shanno (BFGS)
    # ignores bounds.
    problem = OptimizationProblem(
        lambda x: calls.append(x.copy()) or (x[:, 0] - 3.0) ** 2, [[0.5]], Bounds([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="bounds"):
        scipy_minimize(problem, options=ScipyMinimizeOptions(method="BFGS"))
    assert not calls


@pytest.mark.parametrize(
    "scipy_options,token",
    [({"workers": 2}, "workers"), ({"seed": 1}, "seed")],
)
def test_unsupported_de_controls_reject_before_any_objective_work(
    scipy_options: dict[str, bool | int], token: str
) -> None:
    """Parallel workers and adapter-owned keywords are rejected before model evaluation."""
    with pytest.raises(ValueError, match=token):
        ScipyDifferentialEvolutionOptions(scipy_options=scipy_options)


@pytest.mark.parametrize("maxiter", [0, 1])
def test_scipy_de_projects_integer_start_before_all_callbacks(maxiter: int) -> None:
    """Differential evolution projects an integer start before every objective callback."""
    seen = []

    def objective(x: FloatArray) -> FloatArray:
        """Assert that the designs are integer and return (x - 1)**2."""
        np.testing.assert_allclose(x[:, 0], np.rint(x[:, 0]), rtol=0.0, atol=1e-12)
        seen.extend(x[:, 0])
        return (x[:, 0] - 1.0) ** 2

    # Within [0.2, 1.8], the integer one is the only valid coordinate.
    problem = OptimizationProblem(
        objective, [[0.2]], Bounds([0.2], [1.8]), integer_variables=np.array([0])
    )
    result = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(1),
            scipy_options={"maxiter": maxiter, "polish": False, "popsize": 5},
        ),
    )
    assert result.initial_point[0] == pytest.approx(1.0, abs=1e-9)
    assert result.initial_objective_value == pytest.approx(0.0, abs=1e-9)
    assert result.n_iterations <= maxiter
    assert result.counts.objective == len(seen)


# SciPy's trust-constr polish approximates the constraint Hessian by quasi-Newton updates and
# warns "delta_grad == 0.0" when a step leaves the constraint gradient unchanged (here, steps
# along y). The warning is benign and does not concern the batching that this test checks.
@pytest.mark.filterwarnings("ignore:delta_grad == 0.0:UserWarning")
def test_scipy_de_vectorized_mode_sends_each_generation_as_one_batch() -> None:
    """Vectorized differential evolution sends nonempty generation batches and counts them."""
    batches: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch size and return the squared distance to (0.3, 0.4)."""
        batches.append(len(points))
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    # The constrained minimum is (-0.9, 0.4). The feasible strip is 5 % of the box, so some
    # generations have no feasible trial, and SciPy then asks for an empty batch. The
    # polishing step sends single designs.
    problem = OptimizationProblem(
        objective,
        [[-0.95, 0.0]],
        Bounds([-1.0, -1.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda points: points[:, :1] + 0.9),
    )
    result = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=3, scipy_options={"vectorized": True, "maxiter": 30, "popsize": 5}
        ),
    )
    assert result.feasible is True
    assert_allclose(result.point, [-0.9, 0.4], atol=1e-5)
    assert min(batches) >= 1
    assert result.counts.objective == sum(batches)
    assert result.counts.objective_batches == len(batches)
    assert result.counts.objective_batches < result.counts.objective


def test_scipy_de_polish_is_explicit_and_generation_budget_remains_honest() -> None:
    """Polishing can improve the start while the completed generation count stays zero."""
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.371) ** 2, [[0.8]], Bounds([0.0], [1.0]))
    plain = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(4), scipy_options={"maxiter": 0, "polish": False, "popsize": 5}
        ),
    )
    polished = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(4), scipy_options={"maxiter": 0, "polish": True, "popsize": 5}
        ),
    )
    # Polishing consumes rows but completes no generation, so the zero cap stays exhausted.
    assert plain.n_iterations == polished.n_iterations == 0
    assert polished.objective_value <= plain.objective_value + 1e-9
    assert polished.objective_value == pytest.approx(0.0, abs=1e-8)
    assert polished.counts.objective >= plain.counts.objective
    assert polished.budget_exhausted
    assert not polished.converged


def test_scipy_de_population_spread_stop_reports_convergence() -> None:
    """The population-spread stop of SciPy differential evolution reports CONVERGED."""
    result = scipy_differential_evolution(
        _shifted_bowl(),
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(3), scipy_options={"popsize": 5, "polish": False}
        ),
    )
    assert result.n_iterations < 1000
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success and result.converged
    assert not result.budget_exhausted
    assert result.feasible is True
    assert_allclose(result.point, [0.25, -0.5], atol=0.05)


@pytest.mark.parametrize(
    ("adapter", "options", "budget"),
    [
        (scipy_minimize, ScipyMinimizeOptions(), 8),
        (
            scipy_differential_evolution,
            ScipyDifferentialEvolutionOptions(rng=4, scipy_options={"popsize": 5}),
            30,
        ),
    ],
)
def test_scipy_adapters_return_a_budget_stop_instead_of_raising(
    adapter: Callable[..., OptimizationResult],
    options: ScipyMinimizeOptions | ScipyDifferentialEvolutionOptions,
    budget: int,
) -> None:
    """A denied callback batch ends a SciPy run with MAX_EVALUATIONS and a kept design."""
    # A zero budget denies the start evaluation. The positive budget denies a batch inside
    # SciPy: 8 rows stop SLSQP after one iteration; 30 rows stop DE in its second generation.
    for total in (0, budget):
        problem = replace(_shifted_bowl(), evaluation_budget=EvaluationBudget(total=total))
        result = adapter(problem, options=options)
        assert result.status is OptimizationStatus.MAX_EVALUATIONS
        assert not result.success and result.budget_exhausted
        assert result.counts.objective + result.counts.constraints <= total
        if total == 0:
            assert np.isnan(result.objective_value) and result.feasible is None
            assert_allclose(result.point, [-1.5, 1.5], atol=0.0)
        else:
            expected = float(np.sum((result.point - [0.25, -0.5]) ** 2))
            assert result.objective_value == pytest.approx(expected, abs=1e-14)
            # SLSQP accepts no worse iterate on this bowl, and the best population member is no
            # worse than the start member.
            assert result.objective_value <= result.initial_objective_value


def test_scipy_success_without_stationarity_reports_a_stall() -> None:
    """A SciPy success at a design with remaining descent reports STALLED."""
    problem = OptimizationProblem(
        lambda points: np.sum((points - 3.0) ** 2, axis=1),
        [[-4.0, -4.0]],
        Bounds([-5.0, -5.0], [5.0, 5.0]),
    )
    # With ftol=1e3, SLSQP reports success after one step, far from the minimum (3, 3).
    loose = {"ftol": 1e3}
    result = scipy_minimize(problem, options=ScipyMinimizeOptions(scipy_options=loose))
    assert result.backend_result.success
    assert np.linalg.norm(result.point - 3.0) > 0.1
    assert result.status is OptimizationStatus.STALLED
    assert not result.success
    assert "descent rate" in result.message
    unchecked = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(scipy_options=loose, stationarity=None),
    )
    assert unchecked.status is OptimizationStatus.CONVERGED


def test_scipy_stationarity_check_estimates_the_start_gradient_only_for_the_scale() -> None:
    """The stationarity check estimates the start gradient only when it needs the scale."""
    problem = OptimizationProblem(
        lambda points: np.sum((points - 3.0) ** 2, axis=1),
        [[-4.0, -4.0]],
        Bounds([-5.0, -5.0], [5.0, 5.0]),
    )
    loose = {"ftol": 1e3}
    unchecked = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(scipy_options=loose, stationarity=None),
    )
    # SLSQP stops at the start (-4, -4), where the gradient is (-14, -14), so the descent
    # rate and the scale max(1, ||pg_0||_inf) are both 14. One central gradient costs four
    # rows. Tolerance 20 passes unscaled (one gradient). Tolerance 1 passes only the scaled
    # threshold 14 (two gradients). The default 1e-3 fails at the scaled threshold 0.014.
    rows: dict[float | None, int] = {}
    for tolerance in (20.0, 1.0, None):
        result = scipy_minimize(
            problem,
            options=ScipyMinimizeOptions(
                scipy_options=loose, stationarity=StationarityOptions(tolerance=tolerance)
            ),
        )
        assert_allclose(result.point, [-4.0, -4.0], atol=0.0)
        rows[tolerance] = result.counts.objective - unchecked.counts.objective
        expected = OptimizationStatus.STALLED if tolerance is None else OptimizationStatus.CONVERGED
        assert result.status is expected
    assert rows == {20.0: 4, 1.0: 8, None: 8}
    assert "threshold 0.014" in result.message


def test_scipy_success_at_a_stationary_design_reports_converged() -> None:
    """A SciPy success at a first-order stationary design keeps CONVERGED."""
    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    constrained = OptimizationProblem(
        lambda points: (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2,
        [[0.0, 0.0]],
        bounds,
        NonlinearConstraints(inequality=lambda points: points[:, :1] + points[:, 1:2] - 0.5),
    )
    # At (0.2, 0.3) the gradient is a multiple of the active constraint normal.
    result = scipy_minimize(constrained)
    assert_allclose(result.point, [0.2, 0.3], atol=1e-6)
    assert result.status is OptimizationStatus.CONVERGED and result.success
    bounded = OptimizationProblem(
        lambda points: (points[:, 0] - 2.0) ** 2 + (points[:, 1] - 0.5) ** 2,
        [[0.1, 0.1]],
        bounds,
    )
    # L-BFGS-B ends at the active upper bound x = 1. Nelder-Mead stops on the size of its
    # simplex, so the stationarity check does not apply to it.
    for method in ("L-BFGS-B", "Nelder-Mead"):
        result = scipy_minimize(bounded, options=ScipyMinimizeOptions(method=method))
        assert_allclose(result.point, [1.0, 0.5], atol=1e-3)
        assert result.status is OptimizationStatus.CONVERGED and result.success


def test_scipy_stationarity_check_uses_the_derivative_policy() -> None:
    """The derivative policy sets the steps and probe batches of the SciPy stationarity check."""
    calls: list[tuple[str, FloatArray]] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the design rows and return the bowl value of each row."""
        calls.append(("objective", points.copy()))
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Record the design rows and return the residual of x + y <= 0.5."""
        calls.append(("inequality", points.copy()))
        return points[:, :1] + points[:, 1:2] - 0.5

    problem = OptimizationProblem(
        objective,
        [[0.0, 0.0]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=inequality),
    )
    policy = DerivativePolicy(gradient_step=1e-3, jacobian_step=1e-3, evaluation_batch_size=None)
    default = scipy_minimize(problem)
    assert all(points.shape[0] == 1 for _, points in calls)
    calls.clear()
    batched = scipy_minimize(problem, options=ScipyMinimizeOptions(derivative_policy=policy))
    assert default.status is batched.status is OptimizationStatus.CONVERGED
    np.testing.assert_array_equal(batched.point, default.point)
    batches = [index for index, (_, points) in enumerate(calls) if points.shape[0] > 1]
    final_sweeps = {
        kind
        for kind, points in (calls[index] for index in batches)
        if np.max(np.abs(points - batched.point)) < 1e-2
    }
    assert final_sweeps == {"objective", "inequality"}
    for index in batches:
        offsets = np.abs(calls[index][1] - batched.point)
        if np.max(offsets) < 1e-2:
            assert_allclose(np.sort(offsets[offsets > 0.0]), [1e-3] * 4, rtol=1e-9)

    # Leave room for all but one row of the last probe batch, so the batch is denied.
    last = batches[-1]
    rows_before = sum(points.shape[0] for _, points in calls[:last])
    budget = rows_before + calls[last][1].shape[0] - 1
    calls.clear()
    limited = scipy_minimize(
        replace(problem, evaluation_budget=EvaluationBudget(total=budget)),
        options=ScipyMinimizeOptions(derivative_policy=policy),
    )
    assert limited.status is OptimizationStatus.MAX_EVALUATIONS
    assert limited.counts.objective + limited.counts.constraints <= budget
    assert sum(points.shape[0] > 1 for _, points in calls) == len(batches) - 1
