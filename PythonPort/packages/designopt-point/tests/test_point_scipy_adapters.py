"""Check the SciPy minimize and differential evolution adapters.

Analytic bounded problems give known minima. Independent counters check derivative work.
The adapters reject unsupported modes and bound-ignoring methods before any model evaluation.
Integer designs are projected before every callback. Budget statuses describe completed work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.problem import Bounds, FloatArray, OptimizationProblem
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
    """Local and global SciPy wrappers expose common histories and counts."""

    local = scipy_minimize(_shifted_bowl(), options={"maxiter": 30})
    global_result = scipy_differential_evolution(
        _shifted_bowl(),
        seed=60,
        options={"maxiter": 2, "popsize": 4, "polish": False},
    )
    assert local.objective_value < local.initial_objective_value
    assert local.success
    assert np.isfinite(global_result.objective_value)
    assert global_result.counts.objective > 0
    assert_allclose(local.point, [0.25, -0.5], atol=1e-5)
    assert local.objective_value < 1e-9
    assert global_result.problem.bounds.contains(global_result.point)[0]
    assert global_result.objective_value == pytest.approx(
        float(np.sum((global_result.point - [0.25, -0.5]) ** 2)), abs=5e-11
    )


def test_trust_constr_records_its_two_argument_callback() -> None:
    """The advertised solver accepts and records trust-constr iterations."""
    result = scipy_minimize(
        OptimizationProblem(lambda x: (x[:, 0] - 0.5) ** 2, [[0.2]], Bounds([0.0], [1.0])),
        method="trust-constr",
    )
    assert result.success
    assert result.objective_value < 1e-8
    assert result.history


def test_scipy_iteration_budget_retains_termination_reason() -> None:
    """A deliberately exhausted local solve reports a budget outcome."""
    problem = OptimizationProblem(
        lambda x: np.sum((x - 0.7) ** 2, axis=1), [[0.0]], Bounds([0.0], [1.0])
    )
    result = scipy_minimize(problem, options={"maxiter": 1})
    assert not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS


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
    result = scipy_minimize(problem, method="trust-exact", gradient=gradient, hessian=hessian)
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

    kept = scipy_minimize(problem, gradient=gradient)
    compact = scipy_minimize(problem, gradient=gradient, retain_backend_result=False)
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
        scipy_minimize(problem, method="BFGS")
    assert not calls


@pytest.mark.parametrize(
    "options,token", [({"vectorized": True}, "vectorized"), ({"workers": 2}, "workers")]
)
def test_unsupported_de_modes_reject_before_any_objective_work(
    options: dict[str, Any], token: str
) -> None:
    """Unsupported parallel or vectorized modes fail before model evaluation."""

    def objective(points: np.ndarray) -> np.ndarray:
        raise AssertionError("mode must reject before the model runs")

    problem = OptimizationProblem(objective, [[0.0]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match=token):
        scipy_differential_evolution(problem, options=options)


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
        problem, seed=1, options={"maxiter": maxiter, "polish": False, "popsize": 5}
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
        problem, seed=4, options={"maxiter": 0, "polish": False, "popsize": 5}
    )
    polished = scipy_differential_evolution(
        problem, seed=4, options={"maxiter": 0, "polish": True, "popsize": 5}
    )
    assert plain.n_iterations == polished.n_iterations == 0
    assert polished.objective_value <= plain.objective_value + 1e-9
    assert polished.objective_value == pytest.approx(0.0, abs=1e-8)
    assert polished.counts.objective >= plain.counts.objective
    assert polished.budget_exhausted
    assert not polished.converged
