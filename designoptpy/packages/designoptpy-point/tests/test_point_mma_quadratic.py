# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check conservative convex separable quadratic approximations in constrained optimization."""

from collections.abc import Callable

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    Bounds,
    EvaluationBudget,
    MmaIteration,
    MmaOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    method_of_moving_asymptotes,
    mma_subproblem,
)
from designoptpy.point.benchmarks import hock_schittkowski


def test_quadratic_requires_conservative_globalization_and_centered_data() -> None:
    """Reject invalid modes and attempts to interpret reciprocal coefficients as quadratics."""
    with pytest.raises(ValueError, match="approximation"):
        MmaOptions(approximation="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="globalization"):
        MmaOptions(approximation="quadratic")
    options = MmaOptions(globalization="conservative", approximation="quadratic")
    with pytest.raises(ValueError, match="approximation"):
        mma_subproblem([0], [1], [1], [0], [-2], [2], [-1], [1], options=options)


@pytest.mark.parametrize("number", [18, 30, 37])
def test_quadratic_reaches_the_constrained_reference_solution(number: int) -> None:
    """Clipped steps and changing active sets must still reach a checked stationary design."""
    case = hock_schittkowski(number)
    options = MmaOptions(globalization="conservative", approximation="quadratic", tolerance=1e-12)
    result = method_of_moving_asymptotes(case.problem, options=options)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    np.testing.assert_allclose(result.point, case.design, atol=1e-5)
    assert result.objective_value == pytest.approx(case.value, abs=1e-7)
    for step in result.history:
        assert isinstance(step, MmaIteration) and step.subproblem is not None
        assert np.all((step.lower_bound <= step.point) & (step.point <= step.upper_bound))
        assert step.subproblem.barrier_parameter is None
        assert step.subproblem.residual_norm is not None
        assert step.subproblem.residual_norm <= options.subproblem_tolerance


@pytest.mark.parametrize("limit", [1, 200])
def test_coupled_dual_checks_both_active_rows_before_accepting(limit: int) -> None:
    """Check two simultaneous multipliers and keep the incumbent on an incomplete solve."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x @ [-3.8, -3.2],
        [0, 0],
        [-0.5, -0.5],
        [0.5, 0.5],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.column_stack((x[:, 0], x.sum(axis=1))) - [0.265, 0.565]
        ),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(
            globalization="conservative",
            approximation="quadratic",
            raa0=1,
            max_iterations=1,
            subproblem_max_iterations=limit,
        ),
        gradient_function=lambda *_: np.array([-3.8, -3.2]),
        jacobian_function=lambda *_: (np.array([[1.0, 0.0], [1.0, 1.0]]), np.empty((0, 2))),
    )
    assert result.counts.subproblems == 1
    if limit == 1:
        assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
        assert not result.history and result.counts.objective == 1
        np.testing.assert_array_equal(result.point, [0, 0])
        return
    # At (0.2, 0.3) the common quadratic term is 0.065. Both model constraints
    # vanish and the weighted gradient is (-3.8, -3.2) + (3, 2) + 4 * (0.2, 0.3).
    (step,) = result.history
    assert isinstance(step, MmaIteration) and step.subproblem is not None
    assert step.subproblem.multipliers is not None
    np.testing.assert_allclose(step.subproblem.multipliers, [1, 2], atol=1e-6)
    np.testing.assert_allclose(result.point, [0.2, 0.3], atol=1e-7)
    assert step.subproblem.objective_value == pytest.approx(-1.655)
    np.testing.assert_array_equal(step.subproblem.artificial_variables, [0, 0])


def test_positive_relaxation_keeps_the_measured_violation() -> None:
    """A low artificial cost can permit a clipped step to an infeasible design."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [0.2],
        [0],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.5),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(
            globalization="conservative",
            approximation="quadratic",
            artificial_linear_cost=0.3,
            max_iterations=1,
        ),
    )
    (step,) = result.history
    assert isinstance(step, MmaIteration) and step.subproblem is not None
    assert not step.feasible and step.monotonicity_verified is False
    # The upper bound gives y = 0.5 + 0.01 * 0.8**2 / 2 and lambda = c + d * y.
    np.testing.assert_array_equal(result.point, [1.0])
    assert step.subproblem.multipliers is not None
    np.testing.assert_allclose(step.subproblem.artificial_variables, [0.5032])
    np.testing.assert_allclose(step.subproblem.multipliers, [0.8032])


@pytest.mark.parametrize("budget", [None, EvaluationBudget(total=5)])
def test_quadratic_retry_uses_the_scaled_distance_and_counts_trials(
    budget: EvaluationBudget | None,
) -> None:
    """A rejected custom trial changes one row without spending a second derivative batch."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 1],
        [7, 1],
        [7, 0],
        [7, 2],
        constraints=NonlinearConstraints(inequality=lambda x: (x[:, 1:] - 1) ** 2 - 1),
        evaluation_budget=budget,
    )

    def propose(
        objective: Callable[[FloatArray], FloatArray],
        start: FloatArray,
        bounds: Bounds,
        constraint: Callable[[FloatArray], FloatArray],
    ) -> tuple[FloatArray, bool]:
        """Check both model callbacks on a batch containing the center and a trial."""
        np.testing.assert_array_equal(start, [1, 0])
        trial = np.array([1.5, 0])
        rows = np.stack((start, trial))
        assert bounds.contains(rows).all()
        np.testing.assert_allclose(objective(rows), [-1, -1.5 + 0.01 / 32])
        np.testing.assert_allclose(constraint(rows)[:, 0], [-1, -1 + next(parameters) / 32])
        return trial, True

    # The distance is (0.5 / 2)**2 / 2. A correction of 8 covers the observed 0.25.
    parameters = iter([0.01, 0.1, 1.0, 8.8])
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(
            globalization="conservative", approximation="quadratic", max_iterations=1
        ),
        subproblem_solver=propose,
        gradient_function=lambda *_: np.array([0.0, -1.0]),
        jacobian_function=lambda *_: (np.zeros((1, 2)), np.empty((0, 2))),
    )
    assert result.counts.gradient == 1
    if budget is not None:
        assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
        assert not result.history and result.counts.subproblems == 2
        np.testing.assert_array_equal(result.point, [7, 1])
        return
    (step,) = result.history
    assert isinstance(step, MmaIteration) and step.rho is not None
    assert step.inner_iterations == 3 and result.counts.subproblems == 4
    assert step.positive_coefficients is None and step.negative_coefficients is None
    assert step.monotonicity_verified is True
    np.testing.assert_allclose(step.rho[:, 1], [0.01, 0.1, 1.0, 8.8])
    np.testing.assert_array_equal(result.point, [7, 1.5])
