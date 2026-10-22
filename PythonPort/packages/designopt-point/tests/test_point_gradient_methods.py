"""Check steepest descent, conjugate gradient, quasi-Newton, and modified Newton methods.

An anisotropic quadratic separates the gradient direction from the curvature-scaled Newton step.
Controlled step lengths expose the conjugate-gradient recurrence and quasi-Newton curvature updates.
Active bounds remove only outward direction components. Sparse records keep their own start point.
Status values must distinguish a stationary result from stalled or rejected progress.
Each record shows when an uphill method direction was replaced by the negative gradient.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import LocalOptions, ModifiedNewtonOptions, OptimizationProblem
from designopt.point.methods.conjugate_gradient import (
    conjugate_gradient,
    fletcher_reeves_coefficient,
)
from designopt.point.methods.modified_newton import modified_newton
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.problem import Bounds, NonlinearConstraints
from designopt.point.results import (
    GradientOptimizationResult,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
)


def _quarter_step(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    direction: FloatArray,
    maximum_step: float,
) -> LineSearchResult:
    """Select a controlled quarter step, respecting the supplied feasible interval."""
    return LineSearchResult(step_size=min(0.25, maximum_step), iterations=(), converged=True)


def _bowl_gradient(objective: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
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


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_local_methods_reach_the_bounded_quadratic_minimum() -> None:
    """Every local method lowers the same bounded quadratic objective."""

    cases: tuple[tuple[Callable[..., OptimizationResult], object], ...] = (
        (steepest_descent, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (conjugate_gradient, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (quasi_newton, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (modified_newton, ModifiedNewtonOptions(max_iterations=8, objective_tolerance=1e-8)),
    )
    for optimizer, options in cases:
        result = optimizer(_shifted_bowl(), options=options)
        assert result.objective_value < result.initial_objective_value
        assert result.n_iterations > 0
        assert result.point_history.shape[0] == (result.n_iterations + 1)
        assert result.problem.bounds.contains(result.point)[0]
        assert result.counts.objective > result.n_iterations
        assert_allclose(result.point, [0.25, -0.5], atol=2e-4)
        assert result.objective_value < 1e-7


@pytest.mark.parametrize(
    "solver", [steepest_descent, conjugate_gradient, quasi_newton, modified_newton]
)
def test_local_solver_can_improve_a_free_coordinate_at_an_active_bound(
    solver: Callable[..., OptimizationResult],
) -> None:
    """A blocked coordinate does not prevent descent in another dimension."""

    def objective(points: FloatArray) -> FloatArray:
        """Reject designs outside the declared simulation domain."""
        assert np.all(points >= 0.0) and np.all(points <= 2.0)
        return (points[:, 0] + 1.0) ** 2 + (points[:, 1] - 1.0) ** 2

    problem = OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [2.0, 2.0]))
    result = solver(problem)
    np.testing.assert_allclose(result.point, [0.0, 1.0], atol=2e-3)
    assert result.objective_value == pytest.approx(1.0, abs=1e-5)


def test_projected_direction_drops_only_the_outward_component_at_an_active_bound() -> None:
    """At the lower bound x = 0, the negative gradient (-2, -1) becomes (0, -1).

    Projection keeps the feasible component, so one blocked coordinate cannot stop all descent.
    A quarter step then moves (0, 1) to (0, 0.75).
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * (points[:, 0] ** 2 + 4.0 * points[:, 1] ** 2),
        initial_design=[0.0, 1.0],
        lower=[0.0, 0.0],
        upper=[2.0, 2.0],
    )
    result = steepest_descent(
        problem,
        options=LocalOptions(max_iterations=1),
        gradient_function=lambda objective, point: np.array([2.0, 1.0]),
        line_search=_quarter_step,
    )
    record = result.history[0]
    assert_allclose(record.search_direction, [0.0, -1.0], atol=1e-12)
    assert_allclose(record.point, [0.0, 0.75], atol=1e-12)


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


@pytest.mark.parametrize("normalize", [False, True])
def test_conjugate_gradient_exact_line_search_reaches_a_quadratic_minimum_in_two_steps(
    normalize: bool,
) -> None:
    """Two exact conjugate-gradient steps minimize f = (x**2 + 10*y**2)/2 from (1, 1).

    On an n-variable quadratic, exact line searches along conjugate directions reach the
    minimum in n steps. The Fletcher--Reeves recurrence gives conjugate directions only at
    the unnormalized scale, so normalizing the line-search copy must not change the iterates.
    """
    curvature = np.diag([1.0, 10.0])

    def exact_step(
        objective: Callable[[FloatArray], float],
        start: FloatArray,
        direction: FloatArray,
        maximum_step: float,
    ) -> LineSearchResult:
        """Return the exact quadratic minimizer along the ray, alpha = -(g.d) / (d.H.d)."""
        alpha = float(-(curvature @ start) @ direction / (direction @ curvature @ direction))
        return LineSearchResult(step_size=min(alpha, maximum_step), iterations=(), converged=True)

    problem = OptimizationProblem.from_bounds(
        lambda points: 0.5 * np.sum((points @ curvature) * points, axis=1),
        [1.0, 1.0],
        [-100.0, -100.0],
        [100.0, 100.0],
    )
    result = conjugate_gradient(
        problem,
        options=LocalOptions(max_iterations=2, normalize_direction=normalize),
        gradient_function=lambda objective, point: curvature @ point,
        line_search=exact_step,
    )
    assert result.n_iterations == 2
    assert_allclose(result.point, [0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    ("current", "previous", "expected"),
    [([3.0, 4.0], [6.0, 8.0], 0.25), ([2.0, 0.0], [1.0, 0.0], 4.0), ([1.0, 1.0], [0.0, 0.0], 0.0)],
)
def test_fletcher_reeves_coefficient_is_the_squared_gradient_norm_ratio(
    current: list[float], previous: list[float], expected: float
) -> None:
    """The coefficient is |g_k|**2 / |g_(k-1)|**2, and a zero previous gradient gives zero."""
    coefficient = fletcher_reeves_coefficient(np.array(current), np.array(previous))
    assert coefficient == pytest.approx(expected, abs=1e-12)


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
        gradient_function=lambda objective, point: 2.0 * point,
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
        gradient_function=lambda objective, point: np.ones_like(point),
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
        gradient_function=lambda objective, point: 2.0 * point,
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


@pytest.mark.parametrize("solver", ["quasi_newton", "sqp"])
def test_selected_bfgs_guard_changes_weak_curvature_steps(solver: str) -> None:
    """A stronger curvature guard changes accepted steps on a literal quadratic."""
    problem = replace(
        _bounded_problem(
            lambda points: 0.005 * points[:, 0] ** 2,
            NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
        ),
        initial_design=np.array([[1.0]]),
    )
    results = []
    for tolerance in (1e-12, 1.1):
        if solver == "quasi_newton":
            result = quasi_newton(
                problem,
                options=LocalOptions(max_iterations=2, curvature_tolerance=tolerance),
                gradient_function=lambda objective, point: 0.01 * point,
                line_search=lambda *args: LineSearchResult(
                    step_size=0.5,
                    iterations=(),
                    converged=True,
                ),
            )
        else:
            result = sequential_quadratic_programming(
                problem,
                options=SqpOptions(max_iterations=2, use_bfgs=True, curvature_tolerance=tolerance),
                gradient_function=lambda objective, point: 0.01 * point,
                line_search_function=lambda *args: LineSearchResult(
                    step_size=1.0,
                    iterations=(),
                    converged=True,
                ),
            )
        results.append(result.point[0])
    expected = [0.4975, 0.990025] if solver == "quasi_newton" else [0.0, 0.9801]
    np.testing.assert_allclose(results, expected, atol=1e-9)


def test_modified_newton_indefinite_hessian_falls_back_with_normalized_bounded_step() -> None:
    """A caller-supplied indefinite Hessian produces a normalized bounded gradient fallback."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.75]),
        np.array([0.0]),
        np.array([1.0]),
    )
    fallback = modified_newton(
        problem,
        options=ModifiedNewtonOptions(max_iterations=1, normalize_direction=True),
        hessian_function=lambda _objective, point: -np.eye(point.size),
    )
    assert fallback.history[0].used_gradient_fallback
    assert np.linalg.norm(fallback.history[0].search_direction) == pytest.approx(1.0, abs=5e-8)
    assert bool(problem.bounds.contains(fallback.point)[0])


def test_modified_newton_rejects_wrong_hessian_width() -> None:
    """A caller-supplied Hessian with the wrong problem dimension is rejected."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [0.75], [0.0], [1.0]
    )
    with pytest.raises(ValueError, match="hessian_function"):
        modified_newton(
            problem,
            options=ModifiedNewtonOptions(max_iterations=1),
            hessian_function=lambda _objective, _point: np.eye(2),
        )


@pytest.mark.parametrize("scale", [1.0, 1e-16, 1e-200, 1e150])
def test_positive_objective_scale_preserves_normalized_motion(scale: float) -> None:
    """Multiplying x squared by a positive constant preserves the normalized half-unit move."""
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=1, normalize_direction=True),
        gradient_function=lambda objective, point: 2.0 * scale * point,
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=0.5, iterations=(), converged=True
        ),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value / scale == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_normalized_direction_has_unit_length_at_extreme_scales(scale: float) -> None:
    """The gradient scale * (3, 4) normalizes to the direction (-0.6, -0.8) at every scale.

    Scaling by the largest component before the norm avoids overflow and underflow.
    A half-unit step then moves (1, 1) to (0.7, 0.6).
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * (3.0 * points[:, 0] + 4.0 * points[:, 1]),
        [1.0, 1.0],
        [-2.0, -2.0],
        [2.0, 2.0],
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=1, normalize_direction=True),
        gradient_function=lambda objective, point: scale * np.array([3.0, 4.0]),
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=0.5, iterations=(), converged=True
        ),
    )
    assert_allclose(result.history[0].search_direction, [-0.6, -0.8], atol=1e-12)
    assert_allclose(result.point, [0.7, 0.6], atol=1e-12)


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        (steepest_descent, LocalOptions(normalize_direction=True)),
        (conjugate_gradient, LocalOptions(normalize_direction=True)),
        (quasi_newton, LocalOptions(normalize_direction=True)),
        (modified_newton, ModifiedNewtonOptions(normalize_direction=True)),
    ],
)
def test_accepted_unrepresentable_step_does_not_certify_convergence(
    solver: Callable[..., OptimizationResult], options: LocalOptions
) -> None:
    """A positive accepted multiplier that cannot change x=1 reports stalled coordinate progress.

    The objective does not change either, so only the unchanged-coordinate check prevents a
    false convergence claim at a design whose gradient is 2.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = solver(
        problem,
        options=options,
        gradient_function=lambda objective, point: 2.0 * point,
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=1e-30, iterations=(), converged=True
        ),
    )
    np.testing.assert_allclose(result.point, [1.0], atol=1e-12)
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success
    assert not result.converged
    assert not result.budget_exhausted


def _rosenbrock(points: FloatArray) -> FloatArray:
    """Evaluate the Rosenbrock function 100*(y - x**2)**2 + (1 - x)**2 for each design row."""
    return 100.0 * (points[:, 1] - points[:, 0] ** 2) ** 2 + (1.0 - points[:, 0]) ** 2


def _rosenbrock_gradient(point: FloatArray) -> FloatArray:
    """Return the analytic Rosenbrock gradient at one design."""
    x, y = point
    return np.array([-400.0 * x * (y - x**2) - 2.0 * (1.0 - x), 200.0 * (y - x**2)])


@pytest.mark.parametrize("solver", [conjugate_gradient, quasi_newton])
@pytest.mark.parametrize("objective_tolerance", [1e-6, 1e-14])
def test_rosenbrock_success_requires_a_small_projected_gradient(
    solver: Callable[..., OptimizationResult], objective_tolerance: float
) -> None:
    """A small objective change alone does not certify the Rosenbrock minimum.

    In the curved Rosenbrock valley, the objective can change little far from x* = (1, 1).
    Success therefore requires the projected gradient max|x - clip(x - g)| at the returned
    design to be within gradient_tolerance; otherwise the stop is STALLED. The default
    objective tolerance stops early, and a tight one reaches a certified minimum.
    The stationarity check costs one gradient beyond the completed iterations.
    """
    lower, upper = np.array([-2.0, -2.0]), np.array([2.0, 2.0])
    problem = OptimizationProblem.from_bounds(_rosenbrock, [-1.2, 1.0], lower, upper)
    options = LocalOptions(objective_tolerance=objective_tolerance)
    result = solver(problem, options=options)
    point = result.point
    stationarity = float(
        np.max(np.abs(point - np.clip(point - _rosenbrock_gradient(point), lower, upper)))
    )
    assert result.status in (OptimizationStatus.CONVERGED, OptimizationStatus.STALLED)
    assert result.success is (result.status is OptimizationStatus.CONVERGED)
    assert result.success is (stationarity <= options.gradient_tolerance)
    assert result.counts.gradient == result.n_iterations + 1


def test_rejected_small_scale_step_does_not_certify_convergence() -> None:
    """An unchanged tiny objective cannot turn a rejected line search into successful stopping."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e-200 * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(normalize_direction=True),
        gradient_function=lambda objective, point: 2e-200 * point,
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=0.0, iterations=(), converged=False
        ),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


@pytest.mark.parametrize("stationary", [True, False])
def test_stationary_and_bound_minima_stop_without_search(stationary: bool) -> None:
    """Exact stationarity and an outward gradient at the constrained minimum retain x=0."""
    shift = 0.0 if stationary else 1.0
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] + shift) ** 2, [0.0], [0.0], [2.0]
    )

    def unexpected_search(*args: object) -> LineSearchResult:
        """Reject a line search when no projected descent direction exists."""
        raise AssertionError("A stationary bound-feasible design needs no line search.")

    result = quasi_newton(
        problem,
        options=LocalOptions(normalize_direction=True),
        line_search=unexpected_search,
        gradient_function=lambda objective, point: 2.0 * (point + shift),
    )
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)
    assert result.success
    assert result.feasible is True


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        (steepest_descent, LocalOptions(normalize_direction=True)),
        (conjugate_gradient, LocalOptions(normalize_direction=True)),
        (modified_newton, ModifiedNewtonOptions(normalize_direction=True)),
    ],
)
def test_gradient_methods_converge_without_a_step_at_a_stationary_start(
    solver: Callable[..., OptimizationResult], options: LocalOptions
) -> None:
    """At x = 0, the gradient of x**2 is zero, so no first-order descent direction exists.

    Normalizing that zero direction must not produce invalid values.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.0]),
        np.array([-1.0]),
        np.array([1.0]),
    )
    result = solver(problem, options=options)
    assert result.status == OptimizationStatus.CONVERGED
    assert result.n_iterations == 0
    assert result.counts.gradient == 1
    assert_allclose(result.point, [0.0], atol=1e-15)


@pytest.mark.parametrize("step", [-1.0, np.inf, 100.0])
def test_local_line_search_rejects_invalid_accepted_multiplier(step: float) -> None:
    """Custom accepted steps remain within the bound-derived line interval."""
    with pytest.raises(ValueError, match="step_size"):
        steepest_descent(
            _bounded_problem(lambda points: (points[:, 0] - 1) ** 2),
            options=LocalOptions(max_iterations=1),
            line_search=lambda *args: LineSearchResult(
                step_size=step, iterations=(), converged=True
            ),
        )


def test_descent_fallback_is_recorded_when_the_newton_direction_ascends() -> None:
    """A Newton direction of a concave objective points uphill; the record shows the fallback.

    For f = -x**2 at x = 0.5 the gradient is -1 and the Hessian is -2, so the Newton direction
    -g/H = -0.5 increases f. With the Hessian check off, the solver keeps that direction until
    the descent check after bound projection replaces it by the negative gradient +1. The
    Hessian-check flag stays False, because the linear solve succeeded.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: -(points[:, 0] ** 2),
        initial_design=[0.5],
        lower=[-1.0],
        upper=[1.0],
    )
    result = modified_newton(
        problem,
        options=ModifiedNewtonOptions(check_positive_definite=False, max_iterations=1),
        gradient_function=lambda objective, point: -2.0 * point,
        hessian_function=lambda objective, point: np.array([[-2.0]]),
    )
    record = result.history[0]
    assert record.descent_fallback
    assert not record.used_gradient_fallback
    assert record.search_direction[0] > 0.0
    assert result.objective_value < result.initial_objective_value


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


def test_history_decimation_keeps_results_and_callback_observations() -> None:
    """A reduced local history preserves numerical results and full callback delivery."""
    from designopt.point.options import LocalOptions

    problem = OptimizationProblem(
        lambda points: np.sum((points - [0.3, 0.4]) ** 2, axis=1),
        [[1.0, 1.0]],
        Bounds([0.0, 0.0], [2.0, 2.0]),
    )
    observed: list[int] = []

    def observe(record: object) -> bool:
        """Collect every completed iteration without requesting termination."""
        from designopt.point.results import IterationRecord

        assert isinstance(record, IterationRecord)
        observed.append(record.iteration)
        return False

    reduced = steepest_descent(
        problem, options=LocalOptions(history_stride=3, stop_callback=observe)
    )
    full = steepest_descent(problem)
    np.testing.assert_allclose(reduced.point, full.point, atol=1e-9)
    assert reduced.n_iterations == full.n_iterations
    assert observed[-1] == reduced.n_iterations
    assert len(observed) == reduced.n_iterations


def test_compact_local_retention_preserves_endpoint_work_and_actual_iterations() -> None:
    """History limits and response or derivative settings preserve numerical results."""
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.9]], Bounds([0.0], [1.0]))

    def step(
        objective: Callable[[FloatArray], float],
        point: FloatArray,
        direction: FloatArray,
        maximum: float,
    ) -> LineSearchResult:
        """Provide controlled small accepted steps so a fixed work budget is used."""
        return LineSearchResult(step_size=min(0.05, maximum), iterations=(), converged=True)

    full = steepest_descent(
        problem, options=LocalOptions(max_iterations=5, objective_tolerance=0.0), line_search=step
    )
    compact = steepest_descent(
        problem,
        options=LocalOptions(
            max_iterations=5,
            objective_tolerance=0.0,
            history_limit=2,
            retain_evaluations=False,
            retain_line_search=False,
            retain_derivatives=False,
        ),
        line_search=step,
    )
    np.testing.assert_allclose(compact.point, full.point, atol=1e-9)
    assert compact.counts == full.counts
    assert compact.n_iterations == full.n_iterations == 5
    assert len(compact.history) <= 2
    assert compact.history[-1].iteration == 5
    assert compact.history[-1].evaluation is None
    assert compact.history[-1].line_search is None
    assert compact.history[-1].gradient.size == 0
    assert compact.evaluation_options is not None
    assert compact.merit_function(compact.point)[0] == pytest.approx(
        compact.objective_value, abs=1e-9
    )
