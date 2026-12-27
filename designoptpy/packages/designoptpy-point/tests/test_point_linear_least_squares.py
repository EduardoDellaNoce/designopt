# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check active-set steps and optimality evidence for linear least squares."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods.linear_least_squares import (
    LinearLeastSquaresIteration,
    LinearLeastSquaresOptions,
    bounded_least_squares,
    nonnegative_least_squares,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_nonnegative_fit_returns_a_free_variable_to_zero() -> None:
    """A negative free solution requires a bound step and a new fit of the other column."""
    fit = nonnegative_least_squares([[2, 1], [1, 1]], [1, 2])
    first, blocked, last = fit.history
    assert isinstance(first, LinearLeastSquaresIteration)
    assert isinstance(blocked, LinearLeastSquaresIteration)
    assert first.entering_variable == 0
    assert_allclose(first.point, [0.8, 0.0])
    # The free solution (-1, 3) lies beyond the first bound along the segment.
    assert blocked.entering_variable == 1
    assert blocked.blocking_variable == 0
    assert_allclose(blocked.step_fraction, 4 / 9)
    assert_allclose(blocked.point, [0, 4 / 3])
    assert_allclose(last.point, [0, 1.5])
    assert_allclose(fit.final_residuals, [0.5, -0.5])
    assert_allclose(fit.objective_value, 0.25)
    assert fit.status == OptimizationStatus.OPTIMAL
    assert fit.success and fit.kkt_satisfied and fit.feasible
    assert fit.counts.subproblems == fit.n_iterations == 3
    assert fit.counts.gradient == 4
    assert fit.counts.objective == fit.counts.constraints == 0


def test_box_fit_releases_the_largest_signed_violation_and_ignores_fixed_variables() -> None:
    """An upper-bound release beats the lower-bound violation despite a larger fixed gradient."""
    fit = bounded_least_squares(np.eye(3), [3, -4, 20], [0, -1, 2], [1, 0, 2])
    first = fit.history[0]
    assert isinstance(first, LinearLeastSquaresIteration)
    assert first.entering_variable == 1
    assert_allclose(first.point, [0, -1, 2])
    assert_allclose(fit.point, [1, -1, 2])
    assert np.all(fit.model.bounds.contains(fit.point_history))
    assert fit.kkt_violation == 0.0
    assert fit.status == OptimizationStatus.OPTIMAL


@pytest.mark.parametrize("number", [32, 33, 34])
def test_linear_reference_minima(number: int) -> None:
    """Recover the Moré-Garbow-Hillstrom minima for full rank and dependent columns."""
    case = more_garbow_hillstrom(number)
    n = len(case.design)
    # A linear residual gives -b at zero and the shifted columns of A at the unit vectors.
    residuals = case.problem.evaluate_residuals(np.vstack([np.zeros(n), np.eye(n)]))
    matrix = (residuals[1:] - residuals[0]).T
    fit = bounded_least_squares(matrix, -residuals[0], np.full(n, -np.inf), np.full(n, np.inf))
    assert fit.status == OptimizationStatus.OPTIMAL
    assert_allclose(fit.objective_value, case.value)
    assert_allclose(fit.merit_function(fit.point), [case.value])


def test_incomplete_fit_has_no_certificate() -> None:
    """A finite first step can leave a signed violation above tolerance."""
    fit = nonnegative_least_squares(
        np.eye(2), [2, 1], options=LinearLeastSquaresOptions(max_iterations=1)
    )
    assert fit.status == OptimizationStatus.MAX_ITERATIONS
    assert fit.kkt_violation == 1.0
    assert fit.budget_exhausted and not fit.success and not fit.kkt_satisfied


def test_callback_has_priority_even_without_history() -> None:
    """A caller can stop at a certified point while discarding all iteration records."""
    observed: list[int] = []

    def stop(record: IterationRecord) -> bool:
        """Stop after the second coordinate reaches its minimizer."""
        observed.append(record.iteration)
        return record.iteration == 2

    fit = nonnegative_least_squares(
        np.eye(2), [2, 1], options=LinearLeastSquaresOptions(history_limit=0, stop_callback=stop)
    )
    assert observed == [1, 2] and not fit.history
    assert fit.status == OptimizationStatus.STOPPED
    assert fit.kkt_satisfied and not fit.success


def test_nonfinite_gradient_cannot_certify_an_active_bound() -> None:
    """Even a gradient with the expected sign must be finite before the test."""
    fit = nonnegative_least_squares([[1e308]], [-2.0])
    assert fit.status == OptimizationStatus.NUMERICAL_ERROR
    assert fit.kkt_violation is None and not fit.success


def test_fit_rejects_bad_dimensions_and_tolerances() -> None:
    """Neither a mismatched right-hand side nor an infinite tolerance defines a valid fit."""
    with pytest.raises(ValueError, match="rhs"):
        nonnegative_least_squares(np.eye(2), [1.0])
    with pytest.raises(ValueError, match="tolerance"):
        LinearLeastSquaresOptions(tolerance=np.inf)
