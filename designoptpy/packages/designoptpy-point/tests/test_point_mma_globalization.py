# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check conservative globalization of the method of moving asymptotes (MMA)."""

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
)


def _trial(
    objective: Callable[[FloatArray], FloatArray],
    start: FloatArray,
    bounds: Bounds,
    constraint: Callable[[FloatArray], FloatArray],
) -> tuple[FloatArray, bool]:
    """Propose the midpoint between the center and the upper bound with zero relaxation."""
    return np.array([(start[0] + bounds.upper[0]) / 2.0, 0.0]), True


def _curved_constraint(budget: EvaluationBudget | None = None) -> OptimizationProblem:
    """Return a problem whose constraint is flat at the first linearization point."""
    return OptimizationProblem.from_bounds(
        lambda rows: -rows[:, 0],
        [0.5],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda rows: (rows[:, :1] - 0.5) ** 2 - 0.5),
        evaluation_budget=budget,
    )


def test_curvature_corrects_only_the_underestimate_and_then_decreases() -> None:
    """Each rejected trial increases only the constraint curvature without new derivatives."""
    result = method_of_moving_asymptotes(
        _curved_constraint(),
        options=MmaOptions(globalization="conservative", max_iterations=2),
        subproblem_solver=_trial,
        gradient_function=lambda _, point: np.array([-1.0]),
        jacobian_function=lambda _, point: (np.array([[2 * point[0] - 1]]), np.empty((0, 1))),
    )
    first, second = result.history
    assert isinstance(first, MmaIteration) and isinstance(second, MmaIteration)
    assert first.rho is not None and second.rho is not None
    # At z=3/4 the flat row needs rho * (2/15) >= 1/16. The first update hits
    # the tenfold cap. The second uses 1.1 * (15/32) = 0.515625.
    np.testing.assert_allclose(first.rho, [[0.01, 0.01], [0.01, 0.1], [0.01, 0.515625]])
    np.testing.assert_allclose(second.rho[0], [0.01, 0.0515625])
    assert first.inner_iterations == 2
    assert first.feasible and first.objective_change == -0.25
    assert second.monotonicity_verified is True
    assert result.counts.gradient == 2
    assert result.counts.subproblems == 4 + second.inner_iterations
    assert result.counts.objective == 1 + result.counts.subproblems


def test_stationary_trial_preserves_the_model_value_at_the_center() -> None:
    """Roundoff in a reciprocal model must not trigger a retry for an unchanged design."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: np.full(len(rows), 0.1),
        [0.5],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda rows: -np.ones_like(rows)),
    )
    result = method_of_moving_asymptotes(problem, options=MmaOptions(globalization="conservative"))
    assert result.status is OptimizationStatus.CONVERGED
    assert result.counts.subproblems == 1
    np.testing.assert_array_equal(result.point, [0.5])


def test_native_conservative_steps_bound_the_objective_at_the_accepted_design() -> None:
    """The native barrier solve checks the upper bound and preserves stationarity evidence."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: (rows[:, 1] - 0.3) ** 2,
        [7.0, 0.8],
        [7.0, 0.0],
        [7.0, 1.0],
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, 1:] - 0.9),
    )
    result = method_of_moving_asymptotes(problem, options=MmaOptions(globalization="conservative"))
    assert result.status is OptimizationStatus.CONVERGED
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    np.testing.assert_allclose(result.point, [7, 0.3], atol=1e-4)
    assert result.counts.subproblems > result.n_iterations
    for step in result.history:
        assert isinstance(step, MmaIteration)
        assert step.positive_coefficients is not None and step.negative_coefficients is not None
        assert step.constant is not None and step.subproblem is not None
        assert step.point[0] == 7.0 and 0.0 <= step.point[1] <= 1.0
        model = (
            step.constant
            + step.positive_coefficients[:, 1] / (step.upper_asymptote[1] - step.point[1])
            + step.negative_coefficients[:, 1] / (step.point[1] - step.lower_asymptote[1])
        )
        assert np.all(model >= [step.objective_value, step.constraints.inequality[0, 0]])
        assert step.feasible and step.objective_change <= 0
        assert step.subproblem.artificial_variables[0] > 0
        assert step.monotonicity_verified is False


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_equality_curvature_checks_both_signs(sign: float) -> None:
    """Only the underestimated signed linearization gains curvature."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: -rows[:, 0],
        [0.5],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(equality=lambda rows: sign * (rows[:, :1] - 0.5) ** 2),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(globalization="conservative", max_iterations=1),
        subproblem_solver=lambda *args: (np.array([0.75, 0.0, 0.0]), True),
        jacobian_function=lambda *_: (np.empty((0, 1)), np.zeros((1, 1))),
    )
    step = result.history[0]
    assert isinstance(step, MmaIteration) and step.rho is not None
    expected = [0.515625, 0.0] if sign > 0 else [0.0, 0.515625]
    np.testing.assert_allclose(step.rho[-1, 1:], expected)
    assert not step.feasible and step.monotonicity_verified is False


@pytest.mark.parametrize(("limit", "curvature"), [(0.8, 0.01), (2.0, 2.0)])
def test_monotonicity_requires_the_model_checks_even_after_history_thinning(
    limit: float,
    curvature: float,
) -> None:
    """A model violation or predicted increase invalidates the claim on later steps."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: -rows[:, 0],
        [0.5],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, :1] - limit),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(
            globalization="conservative", max_iterations=2, history_limit=1, raa0=curvature
        ),
        # Only the first trial fails a model check. The next step is small enough
        # for both the model constraint and the model objective to pass.
        subproblem_solver=lambda _, start, *args: (
            np.array([0.75 if start[0] == 0.5 else 0.76, 0.0]),
            True,
        ),
    )
    (last,) = result.history
    assert isinstance(last, MmaIteration) and last.iteration == 2
    assert last.feasible and last.objective_change < 0 and last.monotonicity_verified is False


@pytest.mark.parametrize("budget", [None, EvaluationBudget(total=5)])
def test_rejected_trial_never_replaces_the_incumbent(budget: EvaluationBudget | None) -> None:
    """An inner limit or budget denial keeps the initial observation and counts attempted solves."""
    result = method_of_moving_asymptotes(
        _curved_constraint(budget),
        options=MmaOptions(
            globalization="conservative", max_inner_iterations=0 if budget is None else 3
        ),
        subproblem_solver=_trial,
        gradient_function=lambda *_: np.array([-1.0]),
        jacobian_function=lambda *_: (np.zeros((1, 1)), np.empty((0, 1))),
    )
    expected = (
        OptimizationStatus.MAX_ITERATIONS if budget is None else OptimizationStatus.MAX_EVALUATIONS
    )
    assert result.status is expected and not result.success
    assert result.n_iterations == 0 and not result.history
    assert result.point[0] == 0.5 and result.objective_value == -0.5
    assert result.counts.subproblems == (1 if budget is None else 2)


def test_conservative_options_require_valid_curvature_and_evidence() -> None:
    """Reject invalid globalization settings before calling the model."""
    with pytest.raises(ValueError, match="globalization"):
        MmaOptions(globalization="always")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="raa0"):
        MmaOptions(globalization="conservative", raa0=0.0)
    with pytest.raises(ValueError, match="stationarity"):
        MmaOptions(globalization="conservative", stationarity=None)
    with pytest.raises(ValueError, match="max_inner_iterations"):
        MmaOptions(max_inner_iterations=-1)
