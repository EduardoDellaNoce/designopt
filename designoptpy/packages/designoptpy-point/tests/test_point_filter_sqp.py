# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Filter acceptance, restoration and evidence in sequential quadratic programming."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    DerivativePolicy,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    StationarityOptions,
)
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.filter_sqp import (
    FilterSqpIteration,
    FilterSqpOptions,
    filter_sqp,
)


@pytest.mark.parametrize("number", [6, 14, 71, 72, 76, 100, 106])
def test_filter_reaches_reference_minimum_and_active_set(number: int) -> None:
    """Check mixed constraints, unbounded coordinates and differently scaled active rows."""
    case = hock_schittkowski(number)
    result = filter_sqp(case.problem)
    assert result.success and result.feasible
    assert result.objective_value == pytest.approx(case.value, abs=1e-6)
    np.testing.assert_allclose(result.point, case.design, atol=5e-5)
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    kkt = result.kkt
    assert kkt is not None
    assert (
        max(
            kkt.primal_residual,
            kkt.stationarity_residual,
            kkt.dual_residual,
            kkt.complementarity_residual,
        )
        <= FilterSqpOptions().tolerance
    )
    active = {
        f"{prefix}{i + 1}"
        for prefix, multipliers in (
            ("lower", kkt.lower_multipliers),
            ("upper", kkt.upper_multipliers),
            ("g", kkt.inequality_multipliers),
        )
        for i in np.flatnonzero(multipliers > 1e-6)
    }
    assert active == set(case.active_set)


def test_stored_pair_blocks_an_objective_step_that_passes_the_ratio_test() -> None:
    """Returning toward the initial objective must respect its stored violation."""
    problem = OptimizationProblem.from_bounds(
        lambda x: 0.5 * x[:, 0] ** 2,
        [0],
        [-2],
        [2],
        constraints=NonlinearConstraints(
            inequality=lambda x: (1 - x[:, 0]) * (1 - x[:, 0] ** 2) * (1 + 12 * x[:, 0] ** 2)
        ),
    )
    # At zero the linearization forces x >= 1. At one the constraint has zero gradient.
    result = filter_sqp(
        problem,
        options=FilterSqpOptions(max_iterations=2),
        gradient_function=lambda _, x: x,
        jacobian_function=lambda _, x: (
            np.array([-1 + 22 * x - 33 * x**2 - 48 * x**3 + 60 * x**4]),
            np.empty((0, 1)),
        ),
    )
    first, second = result.history
    assert isinstance(first, FilterSqpIteration) and isinstance(second, FilterSqpIteration)
    assert first.step_type == "h" and first.accepted
    assert result.filter_entries == ((1.0, 0.0),)
    assert second.step_type == "f" and second.reduction_ratio is not None
    assert second.reduction_ratio > 1 and second.trial_objective < first.objective_value
    assert second.trial_violation > 1 and not second.accepted
    np.testing.assert_array_equal(result.point, first.point)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success


def test_rejected_step_halves_the_radius_and_keeps_the_observation() -> None:
    """A trust face cannot certify stationarity and a bad prediction cannot move the design."""
    problem = OptimizationProblem.from_bounds(lambda x: 50 * (x[:, 0] - 0.25) ** 2, [0], [-4], [4])
    result = filter_sqp(problem)
    assert result.success and result.point[0] == pytest.approx(0.25)
    first, second = result.history[:2]
    assert isinstance(first, FilterSqpIteration) and isinstance(second, FilterSqpIteration)
    assert first.kkt is not None and first.kkt.stationarity_residual == pytest.approx(25)
    assert not first.accepted and first.reduction_ratio is not None and first.reduction_ratio < 0
    assert first.point[0] == 0 and first.objective_value == result.initial_objective_value
    assert second.radius == first.radius / 2
    assert not result.filter_entries


def test_restoration_closes_a_gap_larger_than_the_radius() -> None:
    """Restoration can raise the objective to recover a linearization outside the step box."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [-4],
        [4],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 3),
    )
    result = filter_sqp(problem)
    assert result.success and result.point[0] == pytest.approx(3)
    assert result.restoration_count > 0
    first = result.history[0]
    assert isinstance(first, FilterSqpIteration)
    assert first.step_type == "restoration" and first.accepted
    assert first.trial_violation < 3 and first.trial_objective > 0
    assert result.kkt is not None
    np.testing.assert_allclose(result.kkt.equality_multipliers, [-1], atol=1e-7)


def test_failed_restoration_is_a_local_stop() -> None:
    """A missing linearized direction does not exclude feasible designs on either side."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [-2],
        [2],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] ** 2 - 1),
    )
    result = filter_sqp(problem)
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert result.restoration_count > 0 and not result.success and not result.feasible


def test_incomplete_stationarity_program_prevents_success() -> None:
    """A native multiplier check cannot replace the independent linear program."""
    result = filter_sqp(
        hock_schittkowski(24).problem,
        options=FilterSqpOptions(stationarity=StationarityOptions(simplex_max_iterations=0)),
    )
    assert result.kkt is not None and result.kkt.stationarity_residual < 1e-6
    assert result.status is OptimizationStatus.STALLED and not result.success
    assert result.stationarity_evidence is not None and not result.stationarity_evidence.stationary


def test_budget_denied_verification_keeps_the_design() -> None:
    """A budget that fits two-point probes can deny the three-point verification."""
    problem = OptimizationProblem.from_bounds(lambda x: np.zeros(len(x)), [0], [-1], [1])
    result = filter_sqp(
        problem,
        options=FilterSqpOptions(
            max_evaluations=2,
            derivative_policy=DerivativePolicy(first_derivative_stencil="two-point"),
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.kkt is not None and result.stationarity_evidence is None
    assert result.counts.objective == 2 and result.counts.gradient == 1
    assert result.problem is problem and result.point[0] == 0


def test_callback_sees_the_first_trial_with_history_disabled() -> None:
    """All derivative and trial rows stay inside the box and count toward the budget."""
    objective_rows: list[FloatArray] = []
    constraint_rows: list[FloatArray] = []

    def objective(x: FloatArray) -> FloatArray:
        objective_rows.extend(x.copy())
        return -x[:, 0]

    def inequality(x: FloatArray) -> FloatArray:
        constraint_rows.extend(x.copy())
        return x[:, 0] - 0.75

    problem = OptimizationProblem.from_bounds(
        objective, [0], [0], [1], constraints=NonlinearConstraints(inequality=inequality)
    )
    result = filter_sqp(
        problem, options=FilterSqpOptions(history_limit=0, stop_callback=lambda _: True)
    )
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert not result.history and result.n_iterations == 1 and result.kkt is None
    assert result.counts.objective == len(objective_rows)
    assert result.counts.constraints == len(constraint_rows)
    assert all(0 <= row[0] <= 1 for row in objective_rows + constraint_rows)


def test_filter_options_reject_unusable_thresholds() -> None:
    """Invalid acceptance and radius thresholds must fail before the first callback."""
    with pytest.raises(ValueError, match="sigma"):
        FilterSqpOptions(sigma=np.nan)
    with pytest.raises(ValueError, match="minimum_radius"):
        FilterSqpOptions(minimum_radius=2)
