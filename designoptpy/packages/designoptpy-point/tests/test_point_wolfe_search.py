# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Wolfe evidence, box limits, trial counts and budget stops."""

from collections.abc import Callable
from math import acos, cos, exp, expm1, nextafter, pi, sin
from sys import float_info

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    ApproximateWolfeOptions,
    Bounds,
    EvaluationBudget,
    LineSearchResult,
    OptimizationProblem,
    OptimizationStatus,
    QuasiNewtonOptions,
    StrongWolfeOptions,
    approximate_wolfe_search,
    limited_memory_bfgs,
    quasi_newton,
    strong_wolfe_search,
)
from designoptpy.point.results import GradientIteration


def test_large_step_recovers_the_armijo_limit_of_a_tiny_slope() -> None:
    """The actual decrease is one tenth of the prediction required by ordinary Wolfe."""
    step = 1e308

    def value(x: FloatArray) -> float:
        return 1e-17 * expm1(-1e-303 * x[0])

    def gradient(x: FloatArray) -> FloatArray:
        return np.array([-1e-320 * exp(-1e-303 * x[0])])

    strong = strong_wolfe_search(
        value,
        [0.0],
        [1.0],
        step,
        trial_gradient=gradient,
        options=StrongWolfeOptions(initial_step=step, max_iterations=1),
    )
    assert not strong.converged and strong.acceptance_condition is None
    approximate = approximate_wolfe_search(
        value,
        [0.0],
        [1.0],
        step,
        trial_gradient=gradient,
        options=ApproximateWolfeOptions(initial_step=step, max_iterations=1),
    )
    assert approximate.acceptance_condition == "approximate-wolfe"


@pytest.mark.parametrize("slope,c2", [(-5e-324, 0.9), (-float_info.min, nextafter(1.0, 0.0))])
def test_tiny_slope_still_needs_curvature(slope: float, c2: float) -> None:
    """A rounded curvature threshold must reject an unchanged negative slope."""

    def value(x: FloatArray) -> float:
        return float(slope * x[0])

    def gradient(x: FloatArray) -> FloatArray:
        return np.array([slope])

    strong = strong_wolfe_search(
        value,
        [0.0],
        [1.0],
        1.0,
        trial_gradient=gradient,
        options=StrongWolfeOptions(curvature_fraction=c2, max_iterations=1),
    )
    approximate = approximate_wolfe_search(
        value,
        [0.0],
        [1.0],
        1.0,
        trial_gradient=gradient,
        options=ApproximateWolfeOptions(curvature_fraction=c2, max_iterations=1),
    )
    assert not strong.converged and not approximate.converged


@pytest.mark.parametrize("approximate", [False, True])
def test_overflow_is_not_armijo_evidence(approximate: bool) -> None:
    """A decrease and a much larger required decrease can both overflow to minus infinity."""
    start = acos(15 / 17)
    angle = 2 * pi - acos(-10 / 17) if approximate else pi
    step = 2 * pi * 1e6 + angle - start

    def value(x: FloatArray) -> float:
        return 1.7e308 * cos(x[0])

    def gradient(x: FloatArray) -> FloatArray:
        return np.array([-1.7e308 * sin(x[0])])

    if approximate:
        result = approximate_wolfe_search(
            value,
            [start],
            [1],
            np.inf,
            trial_gradient=gradient,
            options=ApproximateWolfeOptions(initial_step=step, max_iterations=1),
        )
    else:
        result = strong_wolfe_search(
            value,
            [start],
            [1],
            np.inf,
            trial_gradient=gradient,
            options=StrongWolfeOptions(initial_step=step, max_iterations=1),
        )
    assert not result.converged and result.acceptance_condition is None


def test_unbracketed_search_extrapolates_to_the_farther_candidate() -> None:
    """Only the farther cubic candidate satisfies strong curvature within two trials."""
    result = strong_wolfe_search(
        lambda p: float(p[0] ** 4 / 1000 - p[0] ** 3 / 30 + 0.4 * p[0] ** 2 - p[0]),
        [0.0],
        [1.0],
        np.inf,
        trial_gradient=lambda p: p**3 / 250 - p**2 / 10 + 0.8 * p - 1,
        options=StrongWolfeOptions(curvature_fraction=0.01, max_iterations=2),
    )
    assert result.acceptance_condition == "strong-wolfe"


@pytest.mark.parametrize("initial_step", [1e-3, 1e3])
def test_strong_wolfe_meets_both_conditions(initial_step: float) -> None:
    """Check expansion and refinement on Moré and Thuente (1994), equation (5.1)."""
    options = StrongWolfeOptions(initial_step=initial_step, curvature_fraction=0.1)
    result = strong_wolfe_search(
        lambda x: float(-x[0] / (x[0] ** 2 + 2)),
        [0.0],
        [1.0],
        np.inf,
        trial_gradient=lambda x: (x**2 - 2) / (x**2 + 2) ** 2,
        options=options,
    )
    trial = result.accepted_trial
    assert result.converged and result.acceptance_condition == "strong-wolfe"
    assert trial is not None and trial.objective is not None
    t = result.step_size
    assert trial.objective <= options.sufficient_decrease_fraction * t * (-0.5)
    assert trial.directional_derivative == pytest.approx((t**2 - 2) / (t**2 + 2) ** 2)
    assert trial.directional_derivative is not None
    assert abs(trial.directional_derivative) <= options.curvature_fraction * 0.5
    assert result.n_evaluations == result.n_gradient_evaluations == len(result.iterations)


def test_double_secant_satisfies_wolfe_within_three_trials() -> None:
    """On this cubic, the first secant falls short and the second meets ordinary Wolfe."""
    result = approximate_wolfe_search(
        lambda x: float(x[0] ** 3 / 3 - x[0]),
        [0.5],
        [1.0],
        np.inf,
        trial_gradient=lambda x: x**2 - 1,
        options=ApproximateWolfeOptions(curvature_fraction=0.1, max_iterations=3),
    )
    trial = result.accepted_trial
    assert result.acceptance_condition == "wolfe" and trial is not None
    assert trial.directional_derivative is not None and trial.directional_derivative >= -0.075
    assert (
        trial.objective is not None
        and trial.objective <= 0.5**3 / 3 - 0.5 - 7.5e-5 * result.step_size
    )


def test_rounding_can_hide_decrease_only_for_the_approximate_test() -> None:
    """A large constant hides Armijo decrease even when the trial reaches the minimizer."""

    def objective(x: FloatArray) -> float:
        """Return a shifted quadratic with a large constant."""
        return float(1e24 + (x[0] - 1) ** 2)

    strong = strong_wolfe_search(
        objective,
        [0.0],
        [1.0],
        1.0,
        trial_gradient=lambda x: 2 * (x - 1),
        options=StrongWolfeOptions(max_iterations=1),
    )
    assert not strong.converged and strong.step_size == 0
    assert strong.acceptance_condition is None and strong.last_rejected_trial is not None
    approximate = approximate_wolfe_search(
        objective,
        [0.0],
        [1.0],
        1.0,
        trial_gradient=lambda x: 2 * (x - 1),
        options=ApproximateWolfeOptions(retain_history=False),
    )
    assert approximate.converged and approximate.acceptance_condition == "approximate-wolfe"
    assert not approximate.iterations and approximate.accepted_trial is not None
    assert approximate.accepted_trial.directional_derivative == 0


@pytest.mark.parametrize("search", [strong_wolfe_search, approximate_wolfe_search])
def test_only_the_box_boundary_relaxes_curvature(search: Callable[..., LineSearchResult]) -> None:
    """A linear objective reaches the bound with unchanged slope. A step cap cannot qualify."""
    bounds = Bounds(np.array([0.0]), np.array([1.0]))
    for cap, accepted in [(0.5, False), (np.inf, True)]:
        result = search(
            lambda x: -float(x[0]),
            [0.0],
            [1.0],
            cap,
            trial_gradient=lambda x: -np.ones_like(x),
            bounds=bounds,
            starting_value=0.0,
            directional_derivative=-1.0,
        )
        assert result.converged is accepted
        assert result.acceptance_condition == ("bound-endpoint" if accepted else None)
        assert result.step_size == (1.0 if accepted else 0.0)
        assert result.n_evaluations == result.n_gradient_evaluations == 1


@pytest.mark.parametrize("search", [strong_wolfe_search, approximate_wolfe_search])
def test_infinite_barrier_has_no_trial_gradient(search: Callable[..., LineSearchResult]) -> None:
    """The search must shrink past a barrier before requesting another derivative."""

    def gradient(x: FloatArray) -> FloatArray:
        """Differentiate the finite part of the line."""
        assert x[0] < 0.75
        return 2 * (x - 0.2)

    result = search(
        lambda x: float((x[0] - 0.2) ** 2) if x[0] < 0.75 else np.inf,
        [0.0],
        [1.0],
        np.inf,
        trial_gradient=gradient,
    )
    assert result.converged and 0 < result.step_size < 0.75
    assert result.iterations[1].directional_derivative is None
    assert result.n_gradient_evaluations == len(result.iterations) - 1


@pytest.mark.parametrize("search", [strong_wolfe_search, approximate_wolfe_search])
def test_trial_gradients_are_counted_and_reused(search: Callable[..., LineSearchResult]) -> None:
    """A rejected overshoot costs one gradient. An accepted gradient serves the next iteration."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 0.25) ** 2,
        initial_design=[1.0],
        lower=[-2.0],
        upper=[2.0],
    )
    calls: list[float] = []

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Count each gradient sent to the solver."""
        calls.append(float(x[0]))
        return 2 * (x - 0.25)

    for solver in (quasi_newton, limited_memory_bfgs):
        calls.clear()
        result = solver(problem, line_search=search, gradient_function=gradient)
        assert result.success and result.point[0] == pytest.approx(0.25, abs=1e-6)
        assert result.counts.gradient == len(calls) == result.counts.objective
        assert len(calls) == len(set(calls))
        trials = 0
        for record in result.history:
            assert isinstance(record, GradientIteration) and record.line_search is not None
            line = record.line_search
            assert line.n_gradient_evaluations == len(line.iterations) - 1
            trials += len(line.iterations) - 1
        assert len(calls) == trials + 1 and trials > result.n_iterations


def test_trial_callbacks_can_reuse_a_gradient_buffer() -> None:
    """A later trial must not replace the gradient used by the curvature update."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2 + 10 * x[:, 1] ** 2,
        initial_design=[1.0, 1.0],
        lower=[-3.0, -3.0],
        upper=[3.0, 3.0],
    )
    buffer = np.empty(2)

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Return the analytic gradient in shared storage. The scalar is unused."""
        buffer[:] = 2 * x * [1, 10]
        return buffer

    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(max_iterations=3),
        line_search=strong_wolfe_search,
        gradient_function=gradient,
    )
    first = result.history[0]
    assert isinstance(first, GradientIteration)
    np.testing.assert_array_equal(first.gradient, [2.0, 20.0])
    assert result.status == OptimizationStatus.CONVERGED


def test_budget_stop_counts_an_interrupted_analytic_gradient() -> None:
    """A callback counts even if its own scalar evaluation exceeds the budget."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        np.array([[1.0]]),
        Bounds(np.array([-3.0]), np.array([3.0])),
        evaluation_budget=EvaluationBudget(total=3),
    )
    calls = 0

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Request the scalar at the derivative point before returning its gradient."""
        nonlocal calls
        calls += 1
        scalar(x)
        return 2 * x

    result = quasi_newton(problem, line_search=strong_wolfe_search, gradient_function=gradient)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.gradient == calls == 2


def test_incomplete_trial_gradient_cannot_accept_a_step() -> None:
    """A budget stop during a finite-difference trial keeps the previous iterate."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        np.array([[1.0]]),
        Bounds(np.array([-3.0]), np.array([3.0])),
        evaluation_budget=EvaluationBudget(total=5),
    )
    result = quasi_newton(problem, line_search=strong_wolfe_search)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.point[0] == 1.0 and result.n_iterations == 0
    assert result.counts.objective == 5 and result.counts.gradient == 1


def test_wolfe_options_require_consistent_limits() -> None:
    """An invalid slope interval cannot establish a Wolfe step."""
    with pytest.raises(ValueError, match="curvature_fraction"):
        StrongWolfeOptions(sufficient_decrease_fraction=0.1, curvature_fraction=0.1)
    with pytest.raises(ValueError, match="sufficient_decrease_fraction"):
        ApproximateWolfeOptions(sufficient_decrease_fraction=0.5)
    with pytest.raises(ValueError, match="relative_value_tolerance"):
        ApproximateWolfeOptions(relative_value_tolerance=np.inf)
