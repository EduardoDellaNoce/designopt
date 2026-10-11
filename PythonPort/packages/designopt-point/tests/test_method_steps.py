"""Check local optimization directions and histories against hand-calculated steps.

An anisotropic quadratic separates gradient direction from curvature-scaled Newton direction.
Controlled step lengths expose conjugate-gradient recurrence and quasi-Newton curvature decisions.
Sparse records must retain their actual starting point. Bound projection must remove only outward
movement.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.point import LocalOptions, ModifiedNewtonOptions, OptimizationProblem
from designopt.point.methods._gradient import _gradient, _project_direction
from designopt.point.methods.conjugate_gradient import (
    conjugate_gradient,
    fletcher_reeves_coefficient,
)
from designopt.point.methods.modified_newton import modified_newton
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.problem import Bounds, FloatArray
from designopt.point.results import GradientOptimizationResult, LineSearchResult


def _quarter_step(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    direction: FloatArray,
    maximum_step: float,
) -> LineSearchResult:
    """Select a controlled quarter step, respecting the supplied feasible interval."""
    return LineSearchResult(step_size=min(0.25, maximum_step), iterations=(), converged=True)


def _bowl_gradient(
    objective: Callable[[FloatArray], float], point: FloatArray, relative_step: float
) -> FloatArray:
    """Differentiate the analytic bowl (x**2 + 4*y**2)/2."""
    return point * np.array([1.0, 4.0])


def _bowl_hessian(objective: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
    """Return the analytic bowl's constant Hessian."""
    return np.diag([1.0, 4.0])


def _bowl() -> OptimizationProblem:
    """Start the analytic bowl at (2, 1), where its gradient is (2, 4)."""
    return OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * (points[:, 0] ** 2 + 4.0 * points[:, 1] ** 2),
        initial_design=[2.0, 1.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


@pytest.mark.parametrize("solver", [steepest_descent, conjugate_gradient, quasi_newton])
def test_first_gradient_step_records_both_endpoints(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """A quarter of the initial negative gradient moves (2, 1) to (1.5, 0)."""
    result = solver(
        _bowl(),
        options=LocalOptions(max_iterations=1),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
    )
    record = result.history[0]
    assert_allclose(record.starting_point, [2.0, 1.0], atol=1e-12)
    assert_allclose(record.gradient, [2.0, 4.0], atol=1e-12)
    assert_allclose(record.search_direction, [-2.0, -4.0], atol=1e-12)
    assert_allclose(record.point, [1.5, 0.0], atol=1e-12)
    assert_allclose(record.objective_value, 1.125, atol=1e-12)


def test_newton_step_uses_curvature_to_scale_the_direction() -> None:
    """The exact bowl Hessian gives direction (-2, -1), distinct from its gradient."""
    result = modified_newton(
        _bowl(),
        options=ModifiedNewtonOptions(max_iterations=1),
        gradient_function=_bowl_gradient,
        hessian_function=_bowl_hessian,
        line_search=_quarter_step,
    )
    record = result.history[0]
    assert_allclose(record.starting_point, [2.0, 1.0], atol=1e-12)
    assert_allclose(record.search_direction, [-2.0, -1.0], atol=1e-12)
    assert_allclose(record.point, [1.5, 0.75], atol=1e-12)
    assert_allclose(record.objective_value, 2.25, atol=1e-12)
    assert not record.used_gradient_fallback


def test_conjugate_gradient_reports_a_non_descent_restart() -> None:
    """A caller-supplied negative beta produces ascent and restarts with the current gradient.

    A restart removes the ascent recurrence term and restores negative-gradient descent.
    """
    result = conjugate_gradient(
        _bowl(),
        options=LocalOptions(max_iterations=2),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
        conjugacy_coefficient_function=lambda current, previous: -100.0,
    )
    assert not result.history[0].restarted
    restarted = result.history[1]
    assert restarted.restarted
    assert_allclose(restarted.conjugacy_coefficient, 0.0, atol=1e-12)
    assert_allclose(restarted.search_direction, [-1.5, 0.0], atol=1e-12)
    assert_allclose(restarted.point, [1.125, 0.0], atol=1e-12)


def test_conjugate_gradient_retains_a_descent_recurrence() -> None:
    """The second bowl step uses Fletcher--Reeves beta 2.25/20 without restarting."""
    result = conjugate_gradient(
        _bowl(),
        options=LocalOptions(max_iterations=2),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
    )
    record = result.history[1]
    assert not record.restarted
    assert_allclose(record.conjugacy_coefficient, 0.1125, atol=1e-12)
    assert_allclose(record.point, [1.06875, -0.1125], atol=1e-12)


def test_bfgs_history_distinguishes_initialization_from_a_curvature_update() -> None:
    """For x**2, the second step learns inverse curvature 1/2 and ends at 3/4.

    The secant equation sets inverse curvature after the first pair of distinct gradient
    observations.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=2),
        line_search=_quarter_step,
        gradient_function=lambda objective, point, step: 2.0 * point,
    )
    assert result.history[0].update_applied is None
    record = result.history[1]
    assert record.update_applied
    assert not record.reset_to_identity
    assert_allclose(record.inverse_hessian, [[0.5]], atol=1e-12)
    assert_allclose(record.starting_point, [1.0], atol=1e-12)
    assert_allclose(record.point, [0.75], atol=1e-12)


def test_bfgs_history_explains_a_skipped_zero_curvature_update() -> None:
    """A linear objective changes the point but not its gradient, so Broyden-Fletcher-Goldfarb-
    Shanno (BFGS) skips updating.

    The secant curvature is zero because the gradient is constant.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0],
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=2),
        line_search=_quarter_step,
        gradient_function=lambda objective, point, step: np.ones_like(point),
    )
    assert result.history[0].update_applied is None
    record = result.history[1]
    assert record.update_applied is False
    assert not record.reset_to_identity
    assert_allclose(record.inverse_hessian, [[1.0]], atol=1e-12)
    assert_allclose(record.point, [1.5], atol=1e-12)


def test_bfgs_stops_at_an_analytic_stationary_endpoint() -> None:
    """A completed step reaches the quadratic minimum and stops successfully.

    A zero gradient supplies no further descent direction at the analytic minimum.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=2),
        gradient_function=lambda objective, point, step: 2.0 * point,
        line_search=lambda objective, start, direction, maximum: LineSearchResult(
            step_size=min(0.5, maximum),
            iterations=(),
            converged=True,
        ),
    )
    assert_allclose(result.point, [0.0], atol=1e-12)
    assert result.objective_value == pytest.approx(0.0, abs=1e-12)
    assert result.success
    assert result.converged


@pytest.mark.parametrize(
    "solver", [steepest_descent, conjugate_gradient, quasi_newton, modified_newton]
)
def test_sparse_history_keeps_its_own_starting_point(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """The last retained step remains reconstructible without its preceding record."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    # The analytic minimum is zero, but this finite run need not reach it.
    # Reconstruct each retained transition from its own origin and direction.
    options = (ModifiedNewtonOptions if solver is modified_newton else LocalOptions)(
        max_iterations=5,
        history_stride=3,
        objective_tolerance=0.0,
    )
    result = solver(problem, options=options, line_search=_quarter_step)
    last = result.history[-1]
    assert last.iteration == 5
    assert_allclose(
        last.starting_point + last.step_size * last.search_direction,
        last.point,
        atol=1e-10,
    )
    assert_allclose(last.gradient, last.starting_point, atol=1e-7)
    with pytest.raises(ValueError):
        last.starting_point[0] = 100.0


def test_projection_removes_outward_components_at_active_bounds() -> None:
    """A direction at a lower bound cannot move farther below that bound.

    Projection preserves feasible components so one blocked coordinate cannot suppress other
    descent directions.
    """
    direction = _project_direction(
        np.array([-2.0, -1.0]),
        np.array([2.0, 1.0]),
        np.array([0.0, 1.0]),
        Bounds([0.0, 0.0], [2.0, 2.0]),
    )
    assert_allclose(direction, [0.0, -1.0], atol=1e-12)


def test_gradient_estimation_at_a_bound_uses_the_available_domain() -> None:
    """The numerical gradient can differentiate a bowl without probing beyond its box."""

    def bounded_bowl(point: FloatArray) -> float:
        """Evaluate x**2 only on the controlled interval [0, 2]."""
        assert 0.0 <= point[0] <= 2.0
        return float(point[0] ** 2)

    value = _gradient(bounded_bowl, np.array([2.0]), 1e-6, None, Bounds([0.0], [2.0]))
    assert_allclose(value, [4.0], atol=5e-6)


def test_fletcher_reeves_uses_squared_gradient_norms() -> None:
    """Gradient norms five and ten give a Fletcher--Reeves coefficient of one quarter."""
    assert_allclose(fletcher_reeves_coefficient([3.0, 4.0], [6.0, 8.0]), 0.25, atol=1e-12)
