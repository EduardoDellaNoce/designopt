# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check dispatch and retained solver evidence for specialized problems."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import (
    Bounds,
    BranchAndBoundResult,
    CompositeProblem,
    EquationProblem,
    EquationResult,
    LinearProgram,
    MultiFidelityProblem,
    OptimizationStatus,
    ProximalGradientResult,
    StochasticGradientOptions,
    StochasticGradientResult,
    StochasticProblem,
    SuccessiveHalvingOptions,
    SuccessiveHalvingResult,
    describe_solver,
    list_solvers,
    prox_l1,
    solve,
)


@pytest.mark.parametrize("name", ["powell-hybrid", "broyden"])
def test_equation_dispatch_preserves_stationary_nonroot(name: str) -> None:
    """A least-squares minimum above the root tolerance must remain unsuccessful."""
    problem = EquationProblem(lambda x: x**2 + 1, np.zeros(1), jacobian=lambda x: 2 * x[:, None])
    spec = describe_solver(name)
    assert spec in list_solvers(problem_family="equation")
    result = solve(problem, spec)
    assert isinstance(result, EquationResult)
    assert result.status is OptimizationStatus.RESIDUAL_STATIONARY and not result.success
    with pytest.raises(ValueError, match="EquationProblem"):
        solve(problem, "dogbox")


def test_proximal_dispatch_keeps_the_gradient_mapping_check() -> None:
    """Dispatch must count the proximal calls used to verify a soft-thresholded solution."""
    problem = CompositeProblem(
        lambda x: 0.5 * (x[:, 0] - 3) ** 2,
        lambda x: x - 3,
        prox_l1,
        lambda x: np.abs(x[:, 0]),
        np.zeros(1),
    )
    result = solve(problem, "proximal-gradient")
    assert isinstance(result, ProximalGradientResult)
    assert result.success and result.counts.subproblems >= 2
    assert_allclose(result.point, [2.0])


def test_stochastic_dispatch_keeps_sample_counts() -> None:
    """Training and the two stationarity checks each require a full gradient here."""
    problem = StochasticProblem(
        lambda x, i: 0.5 * (x[:, 0] - i) ** 2,
        lambda x, i: x - i[:, None],
        n_samples=3,
        initial_design=np.zeros(1),
    )
    options = StochasticGradientOptions(learning_rate=1.0, max_iterations=1, rng=3)
    result = solve(problem, "stochastic-gradient", options=options)
    assert isinstance(result, StochasticGradientResult)
    assert result.success and result.counts.gradient == 9
    assert_allclose(result.point, [1.0])
    with pytest.raises(ValueError, match="workflow"):
        solve(problem, "stochastic-gradient", return_best_feasible=True)


def test_named_integer_solver_preserves_the_original_model() -> None:
    """A named integer solve must not return the fractional minimum of the relaxation."""
    program = LinearProgram(
        np.array([-1.0]),
        0.0,
        Bounds(np.array([0.0]), np.array([3.0])),
        np.array([[2.0]]),
        np.array([3.0]),
        integer_variables=np.array([0]),
    )
    result = solve(program, "branch-and-bound")
    assert isinstance(result, BranchAndBoundResult)
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.objective_value == result.lower_bound == -1.0
    assert result.problem.has_integer_variables
    with pytest.raises(ValueError, match="workflow"):
        solve(program, "branch-and-bound", log_evaluations=True)


def test_halving_dispatch_preserves_resource_accounting() -> None:
    """A promotion consumes another row and charges the full higher resource."""
    problem = MultiFidelityProblem(
        lambda x, r: x[:, 0] / r, Bounds(np.zeros(1), np.ones(1)), 1, 3, resource_budget=6
    )
    spec = describe_solver("successive-halving")
    assert spec in list_solvers(problem_family="multi-fidelity")
    result = solve(problem, spec, options=SuccessiveHalvingOptions(rng=42))
    assert isinstance(result, SuccessiveHalvingResult)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert (result.counts.objective, result.counts.resource) == (4, 6)
    with pytest.raises(ValueError, match="MultiFidelityProblem"):
        solve(problem, "bayesian")
