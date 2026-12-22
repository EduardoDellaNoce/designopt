# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check steepest descent, conjugate gradient, quasi-Newton, and modified Newton methods.

Records show steps, restarts, curvature updates, Hessian shifts, and stop statuses.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    ConjugateGradientOptions,
    LocalOptions,
    ModifiedNewtonOptions,
    OptimizationProblem,
    QuasiNewtonOptions,
    objective_change_within_tolerance,
)
from designoptpy.point.line_search import GoldenSectionOptions, backtracking_search
from designoptpy.point.methods.conjugate_gradient import (
    ConjugacyCoefficientFunction,
    conjugate_gradient,
    dai_yuan_coefficient,
    fletcher_reeves_coefficient,
    hager_zhang_coefficient,
    hestenes_stiefel_coefficient,
    polak_ribiere_plus_coefficient,
)
from designoptpy.point.methods.modified_newton import modified_newton
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.problem import Bounds, NonlinearConstraints
from designoptpy.point.results import (
    GradientOptimizationResult,
    IterationRecord,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
)


def _options_for(solver: Callable[..., OptimizationResult], **fields: object) -> LocalOptions:
    """Return the options record of ``solver`` with ``fields``."""
    if solver is conjugate_gradient:
        return ConjugateGradientOptions(**fields)  # type: ignore[arg-type]
    if solver is quasi_newton:
        return QuasiNewtonOptions(**fields)  # type: ignore[arg-type]
    if solver is modified_newton:
        return ModifiedNewtonOptions(**fields)  # type: ignore[arg-type]
    return LocalOptions(**fields)  # type: ignore[arg-type]


def _quarter_step(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    direction: FloatArray,
    maximum_step: float,
    *,
    starting_value: float,
    directional_derivative: float,
    trial_gradient: Callable[[FloatArray], FloatArray],
    bounds: Bounds,
) -> LineSearchResult:
    """Accept the multiplier 0.25, capped by maximum_step, without evaluating anything."""
    return LineSearchResult(step_size=min(0.25, maximum_step), iterations=(), converged=True)


def _bowl_gradient(objective: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
    """Return the analytic gradient (x, 4*y) of the bowl (x**2 + 4*y**2)/2."""
    return point * np.array([1.0, 4.0])


def _bowl_hessian(objective: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
    """Return the constant bowl Hessian diag(1, 4)."""
    return np.diag([1.0, 4.0])


def _bowl() -> OptimizationProblem:
    """Return the bowl (x**2 + 4*y**2)/2 on [-5, 5]**2, started at (2, 1)."""
    # The start gradient (2, 4) separates gradient scaling from Newton scaling.
    return OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * (points[:, 0] ** 2 + 4.0 * points[:, 1] ** 2),
        initial_design=[2.0, 1.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return the squared distance to (0.25, -0.5) on [-2, 2]**2 from the given starts."""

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
    """Return a one-variable problem on [-2, 2] started at 0; the default objective is x**2."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_local_methods_reach_the_bounded_quadratic_minimum() -> None:
    """Every local method reaches the minimum of a bounded quadratic with full history."""

    cases: tuple[tuple[Callable[..., OptimizationResult], LocalOptions], ...] = (
        (steepest_descent, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (conjugate_gradient, ConjugateGradientOptions(max_iterations=8, objective_tolerance=1e-8)),
        (quasi_newton, QuasiNewtonOptions(max_iterations=8, objective_tolerance=1e-8)),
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
    """A blocked bound coordinate does not stop descent along a free coordinate."""

    def objective(points: FloatArray) -> FloatArray:
        """Return (x + 1)**2 + (y - 1)**2 and fail for designs outside [0, 2]**2."""
        assert np.all(points >= 0.0) and np.all(points <= 2.0)
        return (points[:, 0] + 1.0) ** 2 + (points[:, 1] - 1.0) ** 2

    # The constrained minimum is (0, 1), where the negative gradient points out of x >= 0.
    problem = OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [2.0, 2.0]))
    result = solver(problem)
    np.testing.assert_allclose(result.point, [0.0, 1.0], atol=2e-3)
    assert result.objective_value == pytest.approx(1.0, abs=1e-5)


def test_projected_direction_drops_only_the_outward_component_at_an_active_bound() -> None:
    """At an active bound, projection removes only the outward direction component."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * (points[:, 0] ** 2 + 4.0 * points[:, 1] ** 2),
        initial_design=[0.0, 1.0],
        lower=[0.0, 0.0],
        upper=[2.0, 2.0],
    )
    # At x = 0 the gradient (2, 1) projects to the direction (0, -1);
    # a quarter step then moves (0, 1) to (0, 0.75).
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
    """A gradient step records its start, gradient, direction, and endpoint."""
    result = solver(
        _bowl(),
        options=_options_for(solver, max_iterations=1),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
    )
    # A quarter step along (-2, -4) moves (2, 1) to (1.5, 0), with objective 1.125.
    record = result.history[0]
    assert_allclose(record.starting_point, [2.0, 1.0], atol=1e-12)
    assert_allclose(record.gradient, [2.0, 4.0], atol=1e-12)
    assert_allclose(record.search_direction, [-2.0, -4.0], atol=1e-12)
    assert_allclose(record.point, [1.5, 0.0], atol=1e-12)
    assert_allclose(record.objective_value, 1.125, atol=1e-12)


def test_newton_step_uses_curvature_to_scale_the_direction() -> None:
    """Modified Newton scales the direction by curvature rather than using the gradient."""
    result = modified_newton(
        _bowl(),
        options=ModifiedNewtonOptions(max_iterations=1),
        gradient_function=_bowl_gradient,
        hessian_function=_bowl_hessian,
        line_search=_quarter_step,
    )
    # diag(1, 4) maps the gradient (2, 4) to the direction (-2, -1).
    # The Hessian is positive definite, so the identity shift stays zero.
    record = result.history[0]
    assert_allclose(record.starting_point, [2.0, 1.0], atol=1e-12)
    assert_allclose(record.search_direction, [-2.0, -1.0], atol=1e-12)
    assert_allclose(record.point, [1.5, 0.75], atol=1e-12)
    assert_allclose(record.objective_value, 2.25, atol=1e-12)
    assert record.hessian_shift == 0.0


def test_conjugate_gradient_reports_a_non_descent_restart() -> None:
    """A non-descent conjugate direction restarts and records raw and effective coefficients."""
    directions: list[FloatArray] = []

    def coefficient(current: FloatArray, previous: FloatArray, direction: FloatArray) -> float:
        """Record the previous direction and force a non-descent recurrence."""
        directions.append(direction.copy())
        return -100.0

    result = conjugate_gradient(
        _bowl(),
        options=ConjugateGradientOptions(max_iterations=2),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
        conjugacy_coefficient_function=coefficient,
    )
    assert_allclose(directions, [[0.0, 0.0], [-2.0, -4.0]], atol=1e-12)
    # At (1.5, 0) the direction -(1.5, 0) - 100 * (-2, -4) ascends, so the fallback uses
    # -(1.5, 0). The first step also records the raw coefficient but always uses zero.
    assert result.history[0].conjugacy_coefficient == -100.0
    assert result.history[0].effective_coefficient == 0.0
    assert not result.history[0].restarted
    restarted = result.history[1]
    assert restarted.restarted
    assert restarted.descent_fallback
    assert_allclose(restarted.conjugacy_coefficient, -100.0, atol=1e-12)
    assert_allclose(restarted.effective_coefficient, 0.0, atol=1e-12)
    assert_allclose(restarted.search_direction, [-1.5, 0.0], atol=1e-12)
    assert_allclose(restarted.point, [1.125, 0.0], atol=1e-12)


def test_conjugate_gradient_restarts_when_the_blocked_set_changes() -> None:
    """A newly blocked coordinate restarts the conjugate recurrence on the free subspace."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] + 1.0) ** 2 + 0.5 * points[:, 1] ** 2,
        [1.0, 1.0],
        [0.0, -3.0],
        [3.0, 3.0],
    )
    result = conjugate_gradient(
        problem,
        options=ConjugateGradientOptions(max_iterations=2),
        gradient_function=lambda objective, point: np.array([2.0 * (point[0] + 1.0), point[1]]),
        line_search=_quarter_step,
    )
    # The first quarter step moves (1, 1) along -(4, 1) to the bound x = 0. The old
    # direction is not conjugate on the free y axis, so the next one is -pg = (0, -0.75).
    record = result.history[1]
    assert_allclose(record.starting_point, [0.0, 0.75], atol=1e-12)
    assert record.restarted
    assert not record.descent_fallback
    assert record.effective_coefficient == 0.0
    assert_allclose(record.search_direction, [0.0, -0.75], atol=1e-12)


_QUARTER_STEP_COEFFICIENTS = (
    (ConjugateGradientOptions(), 9 / 80),
    (ConjugateGradientOptions(beta="polak-ribiere-plus"), 0.0),
    (ConjugateGradientOptions(beta="hestenes-stiefel"), -3 / 68),
    (ConjugateGradientOptions(beta="dai-yuan"), 9 / 68),
    (ConjugateGradientOptions(beta="hager-zhang"), 339 / 1156),
)


@pytest.mark.parametrize(("options", "expected"), _QUARTER_STEP_COEFFICIENTS)
def test_conjugate_gradient_uses_selected_coefficient(
    options: ConjugateGradientOptions, expected: float
) -> None:
    """A quarter step gives distinct coefficients for every choice, including the default."""
    result = conjugate_gradient(
        _bowl(),
        options=replace(options, max_iterations=2),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
    )
    record = result.history[1]
    # g = (1.5, 0), y = (-0.5, -4), d = (-2, -4), so g.y = -0.75 and d.y = 17.
    assert record.restarted is (expected == 0.0)
    assert record.conjugacy_coefficient == pytest.approx(expected)
    assert_allclose(record.search_direction, [-1.5 - 2 * expected, -4 * expected], atol=1e-12)


def test_powell_restart_discards_a_descent_direction_after_loss_of_orthogonality() -> None:
    """Powell restart uses the current squared norm and keeps the raw coefficient."""
    result = conjugate_gradient(
        _bowl(),
        options=ConjugateGradientOptions(max_iterations=2, restart="powell"),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
    )
    # g.p = 3 is above 0.2 * 2.25 but below 0.2 * 20.
    record = result.history[1]
    assert record.restarted and not record.descent_fallback
    assert record.conjugacy_coefficient == pytest.approx(9 / 80)
    assert record.effective_coefficient == 0.0
    assert_allclose(record.search_direction, [-1.5, 0.0], atol=1e-12)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("options", [option for option, _ in _QUARTER_STEP_COEFFICIENTS])
def test_conjugate_gradient_exact_line_search_reaches_a_quadratic_minimum_in_two_steps(
    normalize: bool,
    options: ConjugateGradientOptions,
) -> None:
    """Normalized or not, two exact conjugate steps minimize (x**2 + 10*y**2)/2."""
    curvature = np.diag([1.0, 10.0])

    def exact_step(
        objective: Callable[[FloatArray], float],
        start: FloatArray,
        direction: FloatArray,
        maximum_step: float,
        *,
        starting_value: float,
        directional_derivative: float,
        trial_gradient: Callable[[FloatArray], FloatArray],
        bounds: Bounds,
    ) -> LineSearchResult:
        """Return the exact quadratic minimizer -(g.d) / (d.H.d), capped by maximum_step."""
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
        options=replace(
            options, max_iterations=3, normalize_direction=normalize, retain_line_search=False
        ),
        gradient_function=lambda objective, point: curvature @ point,
        line_search=exact_step,
    )
    assert result.n_iterations == 2
    assert result.status is OptimizationStatus.CONVERGED
    assert result.history[1].line_search_name == "exact_step"
    assert result.history[1].line_search is None
    assert_allclose(result.point, [0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    ("coefficient", "expected"),
    [
        (fletcher_reeves_coefficient, 1 / 2),
        (polak_ribiere_plus_coefficient, 2 / 5),
        (hestenes_stiefel_coefficient, 4 / 9),
        (dai_yuan_coefficient, 5 / 9),
        (hager_zhang_coefficient, 62 / 81),
    ],
)
def test_conjugacy_coefficients_use_their_closed_form_and_guard_the_denominator(
    coefficient: ConjugacyCoefficientFunction, expected: float
) -> None:
    """A nonorthogonal gradient pair distinguishes all formulas and zero data restart them."""
    # y = (-2, 3), g.y = 4, d.y = 9, d.g = -1.
    current = np.array([1.0, 2.0])
    assert coefficient(current, np.array([3.0, -1.0]), np.array([-3.0, 1.0])) == pytest.approx(
        expected
    )
    for bad in (0.0, np.inf, np.nan):
        vector = np.full(2, bad)
        assert coefficient(current, vector, vector) == 0.0


@pytest.mark.parametrize("name", ["beta", "restart"])
def test_conjugate_gradient_rejects_an_unknown_choice(name: str) -> None:
    """An invalid recurrence option fails before the objective runs."""
    with pytest.raises(ValueError, match=name):
        ConjugateGradientOptions(**{name: "unknown"})


@pytest.mark.parametrize(
    ("current", "previous", "expected"),
    [
        ([3.0, 4.0], [6.0, 8.0], 0.25),
        ([2.0, 0.0], [1.0, 0.0], 4.0),
        ([1.0, 1.0], [0.0, 0.0], 0.0),
        ([1e-9], [2e-9], 0.25),
        ([1e200], [2e200], 0.25),
    ],
)
def test_fletcher_reeves_coefficient_is_the_squared_gradient_norm_ratio(
    current: list[float], previous: list[float], expected: float
) -> None:
    """Fletcher-Reeves is (|g_k| / |g_(k-1)|)**2 without overflow, and 0 for g_(k-1) = 0."""
    coefficient = fletcher_reeves_coefficient(
        np.array(current), np.array(previous), -np.array(previous)
    )
    assert coefficient == pytest.approx(expected, abs=1e-12)


def test_bfgs_history_distinguishes_initialization_from_a_curvature_update() -> None:
    """Quasi-Newton history marks initialization and then a learned curvature update."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(max_iterations=2),
        line_search=_quarter_step,
        gradient_function=lambda objective, point: 2.0 * point,
    )
    # The first secant pair sets the inverse curvature 1/2, so x moves from 1 to 0.75.
    assert result.history[0].update_applied is None
    record = result.history[1]
    assert record.update_applied
    assert_allclose(record.inverse_hessian, [[0.5]], atol=1e-12)
    assert_allclose(record.starting_point, [1.0], atol=1e-12)
    assert_allclose(record.point, [0.75], atol=1e-12)


def test_bfgs_history_explains_a_skipped_zero_curvature_update() -> None:
    """Quasi-Newton skips its update when a linear objective gives zero secant curvature."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0],
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(max_iterations=2),
        line_search=_quarter_step,
        gradient_function=lambda objective, point: np.ones_like(point),
    )
    assert result.history[0].update_applied is None
    record = result.history[1]
    assert record.update_applied is False
    assert_allclose(record.inverse_hessian, [[1.0]], atol=1e-12)
    assert_allclose(record.point, [1.5], atol=1e-12)


def test_bfgs_stops_at_an_analytic_stationary_endpoint() -> None:
    """Quasi-Newton stops successfully at a newly stationary quadratic minimum."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(max_iterations=2),
        gradient_function=lambda objective, point: 2.0 * point,
        line_search=lambda objective, start, direction, maximum, **known: LineSearchResult(
            step_size=min(0.5, maximum),
            iterations=(),
            converged=True,
        ),
    )
    assert_allclose(result.point, [0.0], atol=1e-12)
    assert result.objective_value == pytest.approx(0.0, abs=1e-12)
    assert result.success
    assert result.converged


def test_selected_bfgs_guard_changes_weak_curvature_steps() -> None:
    """A stronger quasi-Newton curvature guard changes weak-curvature steps."""
    problem = replace(
        _bounded_problem(
            lambda points: 0.005 * points[:, 0] ** 2,
            NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
        ),
        initial_design=np.array([[1.0]]),
    )
    results = []
    for tolerance in (1e-12, 1.1):
        result = quasi_newton(
            problem,
            options=QuasiNewtonOptions(max_iterations=2, curvature_tolerance=tolerance),
            gradient_function=lambda objective, point: 0.01 * point,
            line_search=lambda *args, **known: LineSearchResult(
                step_size=0.5,
                iterations=(),
                converged=True,
            ),
        )
        results.append(result.point[0])
    np.testing.assert_allclose(results, [0.4975, 0.990025], atol=1e-9)


def test_modified_newton_shifts_an_indefinite_hessian_into_a_descent_direction() -> None:
    """An indefinite Hessian gets a recorded identity shift that gives a descent direction."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.75]),
        np.array([0.0]),
        np.array([1.0]),
    )
    shifted = modified_newton(
        problem,
        options=ModifiedNewtonOptions(max_iterations=1, normalize_direction=True),
        hessian_function=lambda _objective, point: -np.eye(point.size),
    )
    # The Hessian -1 gets the shift 1e-3 - (-1) = 1.001, so the shifted curvature
    # 0.001 is positive and the Newton direction descends.
    record = shifted.history[0]
    assert record.hessian_shift == pytest.approx(1.001, abs=1e-12)
    assert not record.descent_fallback
    assert_allclose(record.search_direction, [-1.0], atol=1e-12)
    assert bool(problem.bounds.contains(shifted.point)[0])
    assert shifted.objective_value < shifted.initial_objective_value


def test_modified_newton_rejects_a_hessian_of_wrong_width_or_asymmetry() -> None:
    """Modified Newton rejects a Hessian of the wrong width or an asymmetric Hessian."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [0.75], [0.0], [1.0]
    )
    with pytest.raises(ValueError, match="hessian_function"):
        modified_newton(
            problem,
            options=ModifiedNewtonOptions(max_iterations=1),
            hessian_function=lambda _objective, _point: np.eye(2),
        )
    # The asymmetry 1 exceeds 1e-8 times the largest entry 2.
    with pytest.raises(ValueError, match="symmetric"):
        modified_newton(
            _bowl(),
            options=ModifiedNewtonOptions(max_iterations=1),
            gradient_function=_bowl_gradient,
            hessian_function=lambda _objective, _point: np.array([[2.0, 1.0], [0.0, 2.0]]),
        )


def test_modified_newton_with_equal_steps_uses_the_selected_gradient_stencil() -> None:
    """Equal gradient and Hessian steps keep the selected first-derivative stencil."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 3, [1.0], [-2.0], [2.0]
    )
    # For x**3 at x = 1 with h = 1e-4: central 3 + h**2, forward 3 + 3 h + h**2. Equal
    # steps let the three-point gradient reuse the Hessian stencil; two-point must not.
    expected = {"three-point": 3.00000001, "two-point": 3.00030001}
    for stencil, gradient in expected.items():
        result = modified_newton(
            problem,
            options=ModifiedNewtonOptions(
                first_derivative_stencil=stencil,
                gradient_step=1e-4,
                hessian_step=1e-4,
                max_iterations=1,
            ),
        )
        assert result.history[0].gradient[0] == pytest.approx(gradient, abs=1e-8)


@pytest.mark.parametrize("scale", [1.0, 1e-16, 1e-200, 1e150])
def test_positive_objective_scale_preserves_normalized_motion(scale: float) -> None:
    """Positive objective scaling does not change the normalized half-unit move."""
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    # gradient_tolerance=0 keeps the absolute stationarity threshold 1e-6 from stopping
    # the small-scale cases at the start.
    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(
            max_iterations=1, normalize_direction=True, gradient_tolerance=0.0
        ),
        gradient_function=lambda objective, point: 2.0 * scale * point,
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
            step_size=0.5, iterations=(), converged=True
        ),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value / scale == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_normalized_direction_has_unit_length_at_extreme_scales(scale: float) -> None:
    """Normalization gives the direction (-0.6, -0.8) for the gradient scale * (3, 4)."""
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * (3.0 * points[:, 0] + 4.0 * points[:, 1]),
        [1.0, 1.0],
        [-2.0, -2.0],
        [2.0, 2.0],
    )
    # gradient_tolerance=0 keeps the tiny scale from stopping at the start.
    # A half-unit step along (-0.6, -0.8) moves (1, 1) to (0.7, 0.6).
    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(
            max_iterations=1, normalize_direction=True, gradient_tolerance=0.0
        ),
        gradient_function=lambda objective, point: scale * np.array([3.0, 4.0]),
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
            step_size=0.5, iterations=(), converged=True
        ),
    )
    assert_allclose(result.history[0].search_direction, [-0.6, -0.8], atol=1e-12)
    assert_allclose(result.point, [0.7, 0.6], atol=1e-12)


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        (steepest_descent, LocalOptions(normalize_direction=True)),
        (conjugate_gradient, ConjugateGradientOptions(normalize_direction=True)),
        (quasi_newton, QuasiNewtonOptions(normalize_direction=True)),
        (modified_newton, ModifiedNewtonOptions(normalize_direction=True)),
    ],
)
def test_accepted_unrepresentable_step_does_not_certify_convergence(
    solver: Callable[..., OptimizationResult], options: LocalOptions
) -> None:
    """An accepted step that cannot change x = 1 reports no representable progress."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = solver(
        problem,
        options=options,
        gradient_function=lambda objective, point: 2.0 * point,
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
            step_size=1e-30, iterations=(), converged=True
        ),
    )
    # The objective is unchanged too, so only the unchanged-coordinate check prevents
    # a false convergence claim at a design whose gradient is 2.
    np.testing.assert_allclose(result.point, [1.0], atol=1e-12)
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success
    assert not result.converged
    assert not result.budget_exhausted


def _rosenbrock(points: FloatArray) -> FloatArray:
    """Return the Rosenbrock function 100*(y - x**2)**2 + (1 - x)**2, minimal at (1, 1)."""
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
    """A small Rosenbrock objective change alone does not certify a minimum."""
    # Success requires the projected gradient within gradient_tolerance * max(1, |pg_0|).
    # No bound is active at (-1.2, 1). Tolerance 1e-6 stops early; 1e-14 converges.
    lower, upper = np.array([-2.0, -2.0]), np.array([2.0, 2.0])
    start = np.array([-1.2, 1.0])
    problem = OptimizationProblem.from_bounds(_rosenbrock, start, lower, upper)
    options = _options_for(solver, objective_tolerance=objective_tolerance)
    result = solver(problem, options=options)
    point = result.point
    gradient = _rosenbrock_gradient(point)
    blocked = ((point <= lower) & (gradient > 0.0)) | ((point >= upper) & (gradient < 0.0))
    stationarity = float(np.max(np.abs(np.where(blocked, 0.0, gradient))))
    threshold = options.gradient_tolerance * max(
        1.0, float(np.max(np.abs(_rosenbrock_gradient(start))))
    )
    assert result.status in (OptimizationStatus.CONVERGED, OptimizationStatus.STALLED)
    assert result.success is (result.status is OptimizationStatus.CONVERGED)
    # Finite differences differ from the analytic gradient by about 1e-9 here.
    assert result.success is (stationarity <= threshold * (1.0 + 1e-3))
    # The stationarity pass after the stop rule costs one gradient.
    assert result.counts.gradient == result.n_iterations + 1


def test_rejected_small_scale_step_does_not_certify_convergence() -> None:
    """A rejected line search on a tiny objective does not certify convergence."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e-200 * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    # gradient_tolerance=0 keeps the gradient 2e-200 from passing the stationarity test.
    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(normalize_direction=True, gradient_tolerance=0.0),
        gradient_function=lambda objective, point: 2e-200 * point,
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
            step_size=0.0, iterations=(), converged=False
        ),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


@pytest.mark.parametrize(
    "solver", [steepest_descent, conjugate_gradient, quasi_newton, modified_newton]
)
def test_rejected_positive_step_keeps_the_current_design(
    solver: Callable[..., OptimizationResult],
) -> None:
    """A rejected positive step keeps the current design and spends no objective row."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    derivatives: dict[str, Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]] = {
        "gradient_function": lambda objective, point: 2.0 * point
    }
    if solver is modified_newton:
        derivatives["hessian_function"] = lambda objective, point: np.array([[2.0]])
    result = solver(
        problem,
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
            step_size=0.5, iterations=(), converged=False
        ),
        **derivatives,
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert_allclose(result.point, [1.0], atol=0.0)
    assert result.objective_value == 1.0
    assert result.history[-1].step_size == 0.0
    # Exact derivatives leave the initial evaluation as the only objective row.
    assert result.counts.objective == 1


@pytest.mark.parametrize("stationary", [True, False])
def test_stationary_and_bound_minima_stop_without_search(stationary: bool) -> None:
    """Stationary and bound-blocked minima stop before any line search."""
    # Both starts have a zero projected gradient, so no descent direction exists.
    shift = 0.0 if stationary else 1.0
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] + shift) ** 2, [0.0], [0.0], [2.0]
    )

    def unexpected_search(*args: Callable[[FloatArray], float] | FloatArray | float) -> NoReturn:
        """Fail if called, because no projected descent direction exists."""
        raise AssertionError("A stationary bound-feasible design needs no line search.")

    result = quasi_newton(
        problem,
        options=QuasiNewtonOptions(normalize_direction=True),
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
        (conjugate_gradient, ConjugateGradientOptions(normalize_direction=True)),
        (modified_newton, ModifiedNewtonOptions(normalize_direction=True)),
    ],
)
def test_gradient_methods_converge_without_a_step_at_a_stationary_start(
    solver: Callable[..., OptimizationResult], options: LocalOptions
) -> None:
    """A stationary start converges with no step and no invalid normalized direction."""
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
    """A custom line search cannot accept a step outside the bound-derived interval."""
    with pytest.raises(ValueError, match="step_size"):
        steepest_descent(
            _bounded_problem(lambda points: (points[:, 0] - 1) ** 2),
            options=LocalOptions(max_iterations=1),
            line_search=lambda *args, **known: LineSearchResult(
                step_size=step, iterations=(), converged=True
            ),
        )


def test_newton_step_at_an_active_bound_solves_the_free_coordinate_system() -> None:
    """The Newton step at an active bound solves the free-coordinate system only."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (
            points[:, 0] ** 2 + points[:, 0] * points[:, 1] + points[:, 1] ** 2 + 2.0 * points[:, 0]
        ),
        [0.0, 1.0],
        [0.0, -3.0],
        [3.0, 3.0],
    )
    # At (0, 1) the gradient is (3, 2) and x is blocked. H_yy * d_y = -g_y gives (0, -1).
    # The full solve gives (-4/3, -1/3), whose projection (0, -1/3) carries the blocked
    # gradient into y.
    result = modified_newton(
        problem,
        options=ModifiedNewtonOptions(max_iterations=1),
        gradient_function=lambda objective, point: np.array(
            [2.0 * point[0] + point[1] + 2.0, point[0] + 2.0 * point[1]]
        ),
        hessian_function=lambda objective, point: np.array([[2.0, 1.0], [1.0, 2.0]]),
        line_search=_quarter_step,
    )
    record = result.history[0]
    assert record.hessian_shift == 0.0
    assert not record.descent_fallback
    assert_allclose(record.search_direction, [0.0, -1.0], atol=1e-12)


@pytest.mark.parametrize(
    "solver", [steepest_descent, conjugate_gradient, quasi_newton, modified_newton]
)
def test_local_methods_accept_infinite_bounds(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Infinite bounds still let the line search reach the minimum x = 3 of (x - 3)**2."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 3.0) ** 2, [0.0], [-np.inf], [np.inf]
    )
    result = solver(problem)
    assert result.success
    assert_allclose(result.point, [3.0], atol=1e-5)


def test_small_initial_projected_gradient_converges_before_any_step() -> None:
    """A small initial projected gradient converges before any step."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e-8 * points[:, 0] ** 2, [1.0], [0.0], [2.0]
    )
    # The gradient 2e-8 lies below the absolute threshold 1e-6 for initial norms below 1.
    result = steepest_descent(problem, gradient_function=lambda objective, point: 2e-8 * point)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.n_iterations == 0
    assert_allclose(result.point, [1.0], atol=0.0)


@pytest.mark.parametrize(
    "solver", [steepest_descent, conjugate_gradient, quasi_newton, modified_newton]
)
def test_sparse_history_keeps_its_own_starting_point(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """A sparse history record keeps its own start point and immutable derivatives."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    # The analytic minimum is zero, but this finite run need not reach it.
    # Reconstruct each retained transition from its own origin and direction.
    options = _options_for(
        solver,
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
    """History decimation keeps the results and delivers every iteration to the callback."""
    from designoptpy.point.options import LocalOptions

    problem = OptimizationProblem(
        lambda points: np.sum((points - [0.3, 0.4]) ** 2, axis=1),
        [[1.0, 1.0]],
        Bounds([0.0, 0.0], [2.0, 2.0]),
    )
    observed: list[int] = []

    def observe(record: IterationRecord) -> bool:
        """Record each completed iteration and let the optimization continue."""
        from designoptpy.point.results import IterationRecord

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
    """Compact retention keeps the endpoint, work counts, and completed iteration numbers."""
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.9]], Bounds([0.0], [1.0]))

    def step(
        objective: Callable[[FloatArray], float],
        point: FloatArray,
        direction: FloatArray,
        maximum: float,
        *,
        starting_value: float,
        directional_derivative: float,
        trial_gradient: Callable[[FloatArray], FloatArray],
        bounds: Bounds,
    ) -> LineSearchResult:
        """Accept the small multiplier 0.05 so both runs use all five iterations."""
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


def test_custom_line_search_receives_the_known_start_value_and_slope() -> None:
    """A custom line search receives the current value and the slope gradient @ direction."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * (points[:, 0] ** 2 + 4.0 * points[:, 1] ** 2),
        initial_design=[1.0, 1.0],
        lower=[-2.0, -2.0],
        upper=[2.0, 2.0],
    )
    armijo = partial(backtracking_search, bounds=problem.bounds)
    known: list[tuple[float, float, float, float]] = []

    def recording_search(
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
        """Record the solver's start value and slope, then run Armijo backtracking."""
        exact_value = 0.5 * (point[0] ** 2 + 4.0 * point[1] ** 2)
        exact_slope = float(np.array([point[0], 4.0 * point[1]]) @ direction)
        known.append((starting_value, exact_value, directional_derivative, exact_slope))
        return armijo(
            scalar,
            point,
            direction,
            maximum_step,
            starting_value=starting_value,
            directional_derivative=directional_derivative,
        )

    result = quasi_newton(
        problem,
        gradient_function=lambda _scalar, point: np.array([point[0], 4.0 * point[1]]),
        line_search=recording_search,
    )
    assert result.success
    assert known
    for starting_value, exact_value, slope, exact_slope in known:
        assert starting_value == pytest.approx(exact_value, rel=1e-14)
        assert slope == pytest.approx(exact_slope, rel=1e-14)
    # Armijo backtracking evaluates only its trials, so the objective rows are the
    # initial row plus each trial after the start record of each search.
    trials = sum(
        len(record.line_search.iterations) - 1
        for record in result.history
        if record.line_search is not None
    )
    assert result.counts.objective == 1 + trials


def test_adaptive_initial_step_starts_from_the_previous_decrease() -> None:
    """The adaptive first trial of a later search follows the last objective decrease."""
    # The steep quadratic makes the fixed unit first trial far too long. The adaptive first
    # trial of search 2 is 1.01 * 2 * (f_1 - f_0) / (g_2 @ d_2); no step limit replaces it.
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: 50.0 * (x[:, 0] ** 2 + 30.0 * x[:, 1] ** 2),
        initial_design=[2.0, 1.0],
        lower=[-np.inf, -np.inf],
        upper=[np.inf, np.inf],
    )
    gradient = lambda _scalar, x: np.array([100.0 * x[0], 3000.0 * x[1]])  # noqa: E731
    fixed = steepest_descent(
        problem, options=LocalOptions(objective_tolerance=1e-12), gradient_function=gradient
    )
    adaptive = steepest_descent(
        problem,
        options=LocalOptions(objective_tolerance=1e-12, adaptive_initial_step=True),
        gradient_function=gradient,
    )
    assert fixed.success and adaptive.success
    assert_allclose(adaptive.point, [0.0, 0.0], atol=1e-4)
    assert adaptive.counts.objective < fixed.counts.objective
    first, second = adaptive.history[0], adaptive.history[1]
    assert second.line_search is not None
    initial_value = 50.0 * (2.0**2 + 30.0 * 1.0**2)
    expected = (
        1.01
        * 2.0
        * (first.objective_value - initial_value)
        / float(second.gradient @ second.search_direction)
    )
    assert second.line_search.iterations[1].step_size == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "method, options_type, initial_step",
    [
        (quasi_newton, QuasiNewtonOptions, 1.0),
        (modified_newton, ModifiedNewtonOptions, 1.0),
        (modified_newton, ModifiedNewtonOptions, 1e3),
    ],
)
def test_newton_adaptive_initial_step_is_capped_at_the_initial_step(
    method: Callable[..., GradientOptimizationResult],
    options_type: type[QuasiNewtonOptions] | type[ModifiedNewtonOptions],
    initial_step: float,
) -> None:
    """A Newton-type search starts at the adaptive first trial, at most initial_step."""
    # The estimate is about 0.06 for quasi-Newton and about 200 for modified Newton, so the
    # cases cover an estimate below the cap, at the cap, and below a larger cap.
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: 50.0 * (x[:, 0] ** 2 + 30.0 * x[:, 1] ** 2) + x[:, 0] ** 4,
        initial_design=[2.0, 1.0],
        lower=[-np.inf, -np.inf],
        upper=[np.inf, np.inf],
    )
    options = options_type(
        objective_tolerance=1e-12,
        adaptive_initial_step=True,
        retain_derivatives=True,
        line_search=GoldenSectionOptions(initial_step=initial_step),
    )
    result = method(problem, options=options)
    first, second = result.history[0], result.history[1]
    assert second.line_search is not None
    initial_value = 50.0 * (2.0**2 + 30.0 * 1.0**2) + 2.0**4
    estimate = (
        1.01
        * 2.0
        * (first.objective_value - initial_value)
        / float(second.gradient @ second.search_direction)
    )
    expected = min(estimate, initial_step)
    assert second.line_search.iterations[1].step_size == pytest.approx(expected, rel=1e-12)


def test_adaptive_initial_step_keeps_the_fixed_start_after_a_zero_slope() -> None:
    """An underflowed zero slope keeps the fixed first trial instead of dividing by zero."""
    # At x = 1e-80 the gradient 4 x**3 underflows to zero, so the slope of the fallback
    # direction is zero.
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 4, initial_design=[1e-80], lower=[-np.inf], upper=[np.inf]
    )
    statuses = [
        modified_newton(
            problem,
            options=ModifiedNewtonOptions(
                max_iterations=3,
                objective_tolerance=0.0,
                gradient_tolerance=0.0,
                adaptive_initial_step=adaptive,
            ),
            gradient_function=lambda _scalar, x: np.array([4.0 * x[0] ** 3]),
            hessian_function=lambda _scalar, x: np.array([[12.0 * x[0] ** 2]]),
        ).status
        for adaptive in (False, True)
    ]
    assert statuses == [OptimizationStatus.NO_FEASIBLE_STEP] * 2


_REALMAX = float(np.finfo(np.float64).max)

# (previous, current, absolute tolerance, relative tolerance, expected decision)
# Exact rule: |c - p| <= a + r * max(|c|, |p|); NaN or infinite values give False.
# For 1 and 3 with a = r = 0.5 the allowance equals the change 2, so the case passes.
# At +-realmax the change overflows; the scaled rule compares 2 with a / realmax + r.
_OBJECTIVE_CHANGE_CASES: tuple[tuple[float, float, float, float, bool], ...] = (
    (1e6 + 5e-7, 1e6, 1e-6, 0.0, True),
    (1e6 + 0.5, 1e6, 1e-6, 0.0, False),
    (0.0, 0.02, 0.03, 0.0, True),
    (np.inf, 0.0, 1e-6, 0.0, False),
    (np.nan, 0.0, 1e-6, 0.0, False),
    (0.0, 0.0, 0.0, 0.0, True),
    (1.0, 3.0, 0.5, 0.5, True),
    (1.0, 3.0, 0.25, 0.5, False),
    (-_REALMAX, _REALMAX, 0.0, 1.1, False),
    (-_REALMAX, _REALMAX, 0.0, 2.0, True),
    (-_REALMAX, _REALMAX, _REALMAX, 0.5, False),
    (-_REALMAX, _REALMAX, _REALMAX, 1.0, True),
    (-_REALMAX, _REALMAX, 1e-6, 0.0, False),
    *((scale * 100.0, scale * 99.95, 0.0, 0.001, True) for scale in (1e-12, 1.0, 1e12)),
    *((scale * 100.0, scale * 99.0, 0.0, 0.001, False) for scale in (1e-12, 1.0, 1e12)),
)


@pytest.mark.parametrize(
    ("previous", "current", "absolute", "relative", "expected"), _OBJECTIVE_CHANGE_CASES
)
def test_objective_change_criterion_combines_absolute_and_relative_tolerances(
    previous: float, current: float, absolute: float, relative: float, expected: bool
) -> None:
    """The objective-change test returns the reference decision in both input orders."""
    for first, second in ((previous, current), (current, previous)):
        decision = objective_change_within_tolerance(
            first, second, absolute_tolerance=absolute, relative_tolerance=relative
        )
        assert decision is expected


@pytest.mark.parametrize("name", ["absolute_tolerance", "relative_tolerance"])
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_objective_change_criterion_rejects_invalid_tolerances(name: str, value: float) -> None:
    """A negative, NaN, or infinite tolerance raises a ValueError that names it."""
    with pytest.raises(ValueError, match=f"{name} must be finite and nonnegative"):
        objective_change_within_tolerance(1.0, 1.0, **{name: value})


def test_relative_objective_tolerance_two_stops_after_the_first_step() -> None:
    """A relative objective tolerance of two stops local and constrained runs after one step."""
    # |c - p| <= 2 * max(|c|, |p|) always holds, so each run stops at its first test.
    local_problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2 + 10.0 * (x[:, 1] + 2.0) ** 2,
        initial_design=[0.0, 0.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )
    default_local = steepest_descent(local_problem)
    relative_local = steepest_descent(
        local_problem, options=LocalOptions(objective_relative_tolerance=2.0)
    )
    assert default_local.n_iterations > 1
    assert relative_local.n_iterations == 1
    # Steepest descent stops at a design that is not stationary.
    assert relative_local.status is OptimizationStatus.STALLED

    constrained_problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 10.0),
    )
    default_slp = sequential_linear_programming(constrained_problem)
    relative_slp = sequential_linear_programming(
        constrained_problem, options=SlpOptions(objective_relative_tolerance=2.0)
    )
    assert default_slp.n_iterations > 1 and default_slp.success
    assert relative_slp.n_iterations == 1
    # The first sequential linear programming design is not the minimizer x = 2.
    assert relative_slp.success is False


def test_final_projected_gradient_norm_belongs_to_the_returned_design() -> None:
    """The final projected-gradient norm belongs only to the returned design."""
    one_variable = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2, initial_design=[0.0], lower=[-2.0], upper=[2.0]
    )
    converged = steepest_descent(one_variable)
    assert converged.status is OptimizationStatus.CONVERGED
    assert converged.projected_gradient_norm is not None
    assert converged.projected_gradient_norm <= 1e-6

    two_variables = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2 + 10.0 * (x[:, 1] + 2.0) ** 2,
        initial_design=[0.0, 0.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )
    moved = steepest_descent(
        two_variables, options=LocalOptions(max_iterations=1, objective_tolerance=0.0)
    )
    # One step moves the design with no new gradient, so the norm is unavailable.
    assert moved.status is OptimizationStatus.MAX_ITERATIONS
    assert moved.projected_gradient_norm is None

    default = steepest_descent(two_variables)
    lean = steepest_descent(
        two_variables,
        options=LocalOptions(history_limit=1, retain_derivatives=False, retain_line_search=False),
    )
    assert default.projected_gradient_norm is not None
    assert lean.projected_gradient_norm == default.projected_gradient_norm
