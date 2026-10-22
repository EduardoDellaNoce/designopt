"""Check the SciPy minimize and differential evolution adapters.

Analytic bounded problems give known minima. Independent counters check derivative work.
The adapters reject unsupported modes and bound-ignoring methods before any model evaluation.
Integer designs are projected before every callback. Budget statuses describe completed work.
History records reuse the SciPy observation, so objective rows equal SciPy work plus the start.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from typing import Any

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point.adapters import (
    ScipyDifferentialEvolutionOptions,
    ScipyMinimizeOptions,
    scipy_differential_evolution,
    scipy_minimize,
)
from designopt.point.problem import Bounds, NonlinearConstraints, OptimizationProblem
from designopt.point.results import OptimizationStatus


def _shifted_bowl(initial: object = np.array([[-1.5, 1.5]])) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def test_scipy_adapters_share_the_base_result_contract() -> None:
    """Local and global SciPy wrappers expose common histories and counts.

    The global run has no constraints and no polishing, so SciPy evaluates every row that it
    counts in nfev. The adapter adds one row for the initial objective value.
    """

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
    assert global_result.counts.objective == global_result.backend_result.nfev + 1
    assert_allclose(local.point, [0.25, -0.5], atol=1e-5)
    assert local.objective_value < 1e-9
    assert global_result.problem.bounds.contains(global_result.point)[0]
    assert global_result.objective_value == pytest.approx(
        float(np.sum((global_result.point - [0.25, -0.5]) ** 2)), abs=5e-11
    )


def test_scipy_history_costs_no_objective_rows_beyond_scipy_work() -> None:
    """With history retained, objective rows equal SciPy nfev plus the initial-value row.

    L-BFGS-B passes its observation (x, fun) to the callback, so a history record needs no new
    objective call. Each record holds the backend value of its design.
    """
    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count rows of the bowl (x - 0.3)**2 + (y - 0.4)**2."""
        nonlocal rows
        rows += len(points)
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    problem = OptimizationProblem(objective, [[0.9, 0.9]], Bounds([0.0, 0.0], [1.0, 1.0]))
    result = scipy_minimize(problem, options=ScipyMinimizeOptions(method="L-BFGS-B"))
    assert result.history
    assert rows == result.counts.objective == result.backend_result.nfev + 1
    for record in result.history:
        assert record.objective_value == pytest.approx(
            (record.point[0] - 0.3) ** 2 + (record.point[1] - 0.4) ** 2, abs=1e-15
        )


def test_trust_constr_records_its_callback_iterations() -> None:
    """The advertised solver accepts and records trust-constr iterations."""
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
    """A deliberately exhausted local solve reports the limit that stopped it.

    The minimum of the bowl is at (0.7, 0.7); these limits stop every run before it.
    """
    problem = OptimizationProblem(
        lambda x: np.sum((x - 0.7) ** 2, axis=1), [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])
    )
    result = scipy_minimize(
        problem, options=ScipyMinimizeOptions(method=method, scipy_options=scipy_options)
    )
    assert not result.success
    assert result.status is status
    assert result.budget_exhausted


def test_scipy_constraint_groups_run_only_their_own_callback() -> None:
    """Separate constraint callbacks run only for their own SciPy constraint group.

    The minimum of (x - 0.3)**2 + (y - 0.4)**2 subject to x + y <= 0.6 and x = 0.3 is
    (0.3, 0.3). Separate callbacks and one combined callback define the same residuals, so SLSQP
    makes the same group requests and returns the same design. A group request runs one user
    callback in both cases: the callback of its group, or the combined callback. Only the width
    probe at the start and the final feasibility check run both separate callbacks. Thus the
    separate callbacks receive two rows more than the combined callback in total. A request
    that also ran the callback of the other group would double the separate rows instead.
    """
    rows = {"inequality": 0, "equality": 0, "combined": 0}

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows of the residual x + y - 0.6."""
        rows["inequality"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6

    def equality(points: FloatArray) -> FloatArray:
        """Count rows of the residual x - 0.3."""
        rows["equality"] += len(points)
        return points[:, :1] - 0.3

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count rows of both residual groups returned in one call."""
        rows["combined"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6, points[:, :1] - 0.3

    def bowl(points: FloatArray) -> FloatArray:
        """Return the distance squared to (0.3, 0.4)."""
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    separate = scipy_minimize(
        OptimizationProblem(
            bowl,
            [[0.9, 0.9]],
            bounds,
            NonlinearConstraints(inequality=inequality, equality=equality),
        )
    )
    together = scipy_minimize(
        OptimizationProblem(bowl, [[0.9, 0.9]], bounds, NonlinearConstraints(combined=combined))
    )
    assert_allclose(separate.point, [0.3, 0.3], atol=1e-6)
    np.testing.assert_array_equal(separate.point, together.point)
    assert rows["inequality"] + rows["equality"] == rows["combined"] + 2
    assert separate.counts.constraints == rows["inequality"] + rows["equality"]


def test_scipy_reports_actual_analytic_derivative_work() -> None:
    """Gradient/Hessian counts match independently observed calls to the supplied function."""
    calls = {"gradient": 0, "hessian": 0}

    def gradient(point: np.ndarray) -> np.ndarray:
        calls["gradient"] += 1
        return 2.0 * point

    def hessian(point: np.ndarray) -> np.ndarray:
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
    """Analytic derivative functions supplied to the adapter solve a known minimum and retain Python
    evidence.
    """
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.4) ** 2, [[0.8]], Bounds([0.0], [1.0]))

    def gradient(point: FloatArray) -> FloatArray:
        """Differentiate the analytic objective on its supported bounded domain."""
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
    """A bound-incompatible solver cannot evaluate or certify an outside optimum."""
    calls = []
    problem = OptimizationProblem(
        lambda x: calls.append(x.copy()) or (x[:, 0] - 3.0) ** 2, [[0.5]], Bounds([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="bounds"):
        scipy_minimize(problem, options=ScipyMinimizeOptions(method="BFGS"))
    assert not calls


@pytest.mark.parametrize(
    "scipy_options,token",
    [({"vectorized": True}, "vectorized"), ({"workers": 2}, "workers"), ({"seed": 1}, "seed")],
)
def test_unsupported_de_controls_reject_before_any_objective_work(
    scipy_options: dict[str, Any], token: str
) -> None:
    """Parallel or vectorized modes and adapter-owned keywords fail before model evaluation."""
    with pytest.raises(ValueError, match=token):
        ScipyDifferentialEvolutionOptions(scipy_options=scipy_options)


@pytest.mark.parametrize("maxiter", [0, 1])
def test_scipy_de_projects_integer_start_before_all_callbacks(maxiter: int) -> None:
    """Differential evolution callbacks and results use integer-feasible designs."""
    seen = []

    def objective(x: FloatArray) -> FloatArray:
        """Reject fractional integer designs at every callback boundary."""
        np.testing.assert_allclose(x[:, 0], np.rint(x[:, 0]), rtol=0.0, atol=1e-12)
        seen.extend(x[:, 0])
        return (x[:, 0] - 1.0) ** 2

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


def test_scipy_de_polish_is_explicit_and_generation_budget_remains_honest() -> None:
    """Polishing can improve the initial candidate while the completed generation count remains
    zero.
    """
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
    assert plain.n_iterations == polished.n_iterations == 0
    assert polished.objective_value <= plain.objective_value + 1e-9
    assert polished.objective_value == pytest.approx(0.0, abs=1e-8)
    assert polished.counts.objective >= plain.counts.objective
    assert polished.budget_exhausted
    assert not polished.converged
