# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Davidon-Fletcher-Powell (DFP) inverse-Hessian updates and quasi-Newton steps."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    Bounds,
    EvaluationBudget,
    LineSearchResult,
    OptimizationProblem,
    OptimizationStatus,
    QuasiNewtonOptions,
    dfp_inverse_update,
    quasi_newton,
)
from designoptpy.point.differentiation import InverseUpdateForm


@pytest.mark.parametrize("form", ["product", "rank-two"])
def test_dfp_inverse_satisfies_the_secant_equation(form: InverseUpdateForm) -> None:
    """Both DFP forms use the old inverse Hessian to remove its response to the gradient change."""
    # H y = (4, 1), y.T H y = 9 and y.T s = 3.
    matrix, applied = dfp_inverse_update(np.diag([2, 1]), [1, 1], [2, 1], form=form)
    assert applied
    assert_allclose(matrix, np.array([[5, -1], [-1, 11]]) / 9)
    assert_allclose(matrix @ [2, 1], [1, 1])


@pytest.mark.parametrize(
    ("step", "change"),
    [(1.0, -1.0), (1.0, 0.0), (1.0, 1e-200), (1e150, 1e-160)],
)
def test_dfp_skips_unsafe_curvature_or_overflow(step: float, change: float) -> None:
    """DFP preserves the old matrix if either denominator fails or the result overflows."""
    initial = np.eye(1)
    matrix, applied = dfp_inverse_update(initial, [step], [change])
    assert not applied
    assert np.array_equal(matrix, initial)
    assert not np.shares_memory(matrix, initial)


def _bowl() -> OptimizationProblem:
    """Return a quadratic with Hessian diag(1, 2) and minimizer (0, 0)."""
    return OptimizationProblem.from_bounds(
        objective=lambda x: 0.5 * x[:, 0] ** 2 + x[:, 1] ** 2,
        initial_design=[2.0, 1.0],
        lower=[-3.0, -3.0],
        upper=[3.0, 3.0],
    )


def _exact_search(
    scalar: Callable[[FloatArray], float],
    point: FloatArray,
    direction: FloatArray,
    maximum_step: float,
    *,
    starting_value: float,
    directional_derivative: float,
    trial_gradient: Callable[[FloatArray], FloatArray],
    bounds: Bounds,
) -> LineSearchResult:
    """Minimize the quadratic along the search direction using its constant second derivative."""
    curvature = direction[0] ** 2 + 2.0 * direction[1] ** 2
    step = min(maximum_step, -directional_derivative / curvature)
    return LineSearchResult(step_size=step, iterations=(), converged=True)


@pytest.mark.parametrize("update", ["bfgs", "dfp"])
def test_exact_search_reaches_the_minimum_in_two_steps(update: Literal["bfgs", "dfp"]) -> None:
    """DFP and Broyden-Fletcher-Goldfarb-Shanno reach the same minimum with different matrices."""
    result = quasi_newton(
        _bowl(),
        options=QuasiNewtonOptions(update=update, max_iterations=3),
        gradient_function=lambda scalar, x: x * [1.0, 2.0],
        line_search=_exact_search,
    )
    assert result.n_iterations == 2
    assert result.status is OptimizationStatus.CONVERGED
    assert_allclose(result.point, [0.0, 0.0], atol=1e-14)
    assert result.counts.objective == result.counts.gradient == 3
    first, second = result.history
    assert first.update_applied is None and second.update_applied is True
    # The first step is (-4/3, -4/3). The gradient changes by (-4/3, -8/3).
    if update == "dfp":
        assert_allclose(second.inverse_hessian, np.array([[17, -1], [-1, 8]]) / 15)
    else:
        assert_allclose(second.inverse_hessian, np.array([[11, -1], [-1, 5]]) / 9)


def test_dfp_history_records_a_skipped_weak_curvature_pair() -> None:
    """The DFP solver records rejection when relative curvature falls below the selected limit."""
    result = quasi_newton(
        _bowl(),
        options=QuasiNewtonOptions(update="dfp", curvature_tolerance=0.95, max_iterations=2),
        gradient_function=lambda scalar, x: x * [1.0, 2.0],
        line_search=_exact_search,
    )
    # The relative curvature is 3 / sqrt(10), just below 0.95.
    assert result.history[1].update_applied is False
    assert np.array_equal(result.history[1].inverse_hessian, np.eye(2))


def test_dfp_budget_stop_keeps_the_last_accepted_design() -> None:
    """A denied second step keeps the first accepted design and reports no success."""
    result = quasi_newton(
        replace(_bowl(), evaluation_budget=EvaluationBudget(total=2)),
        options=QuasiNewtonOptions(update="dfp"),
        gradient_function=lambda scalar, x: x * [1.0, 2.0],
        line_search=_exact_search,
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 2
    assert_allclose(result.point, [2 / 3, -1 / 3])


def test_quasi_newton_rejects_an_unknown_update() -> None:
    """An invalid update name fails before the solver evaluates the objective."""
    with pytest.raises(ValueError, match="update"):
        QuasiNewtonOptions(update="unknown")  # type: ignore[arg-type]
