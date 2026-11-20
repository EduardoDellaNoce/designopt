# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check steepest descent, conjugate gradient, quasi-Newton, and modified Newton methods.

An anisotropic quadratic separates the gradient direction from the curvature-scaled Newton step.
Controlled step lengths expose the conjugate-gradient recurrence and quasi-Newton curvature updates.
Active bounds remove only outward direction components. Sparse records keep their own start point.
Status values must distinguish a stationary result from stalled or rejected progress.
Each record shows when an uphill method direction was replaced by the negative gradient, and
modified Newton records show the identity shift that repairs indefinite curvature.

Here, feasible means that the configured optimization constraints are satisfied.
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
from designoptpy.point import LocalOptions, OptimizationProblem, objective_change_within_tolerance
from designoptpy.point.line_search import backtracking_search
from designoptpy.point.methods.conjugate_gradient import (
    conjugate_gradient,
    fletcher_reeves_coefficient,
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


def _quarter_step(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    direction: FloatArray,
    maximum_step: float,
    *,
    starting_value: float,
    directional_derivative: float,
) -> LineSearchResult:
    """Select a controlled quarter step, respecting the supplied feasible interval.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar objective callback required by the line-search interface; unused here.
    start : FloatArray
        Finite starting design vector; accepted but unused by this fixed-step callback.
    direction : FloatArray
        Search direction matching start; accepted but unused by this fixed-step callback.
    maximum_step : float
        Nonnegative feasible upper bound on the line multiplier; it can be infinite.
    starting_value : float
        Known value at the start of the line, passed by the solver; unused here.
    directional_derivative : float
        Known slope along the direction at the start, passed by the solver; unused here.

    Returns
    -------
    LineSearchResult
        Controlled accepted multiplier with no trial records and converged set to true.

    Notes
    -----
    The nonnegative feasible interval caps the literal multiplier 0.25. This callback does
    not evaluate or minimize the objective.
    """
    return LineSearchResult(step_size=min(0.25, maximum_step), iterations=(), converged=True)


def _bowl_gradient(objective: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
    """Differentiate the analytic bowl (x**2 + 4*y**2)/2.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar objective callback required by the gradient interface; unused here.
    point : FloatArray
        Finite length-two design vector (x, y).

    Returns
    -------
    FloatArray
        Length-two gradient vector (x, 4*y).

    Notes
    -----
    The two-variable objective is (x**2 + 4*y**2)/2, so its gradient is (x, 4*y). The
    objective argument is unused.
    """
    return point * np.array([1.0, 4.0])


def _bowl_hessian(objective: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
    """Return the analytic bowl's constant Hessian.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar objective callback required by the Hessian interface; unused here.
    point : FloatArray
        Length-two design vector; unused because the Hessian is constant.

    Returns
    -------
    FloatArray
        Constant two-by-two Hessian diag(1, 4).

    Notes
    -----
    Differentiating the bowl gradient gives constant positive definite curvature diag(1, 4).
    The callback arguments are unused.
    """
    return np.diag([1.0, 4.0])


def _bowl() -> OptimizationProblem:
    """Start the analytic bowl at (2, 1), where its gradient is (2, 4).

    No explicit inputs.

    Returns
    -------
    OptimizationProblem
        Bound-only problem for (x**2 + 4*y**2)/2, starting at (2, 1) in [-5, 5]**2.

    Notes
    -----
    The bowl minimizes at (0, 0); its initial gradient (2, 4) distinguishes gradient scaling
    from Newton scaling.
    """
    return OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * (points[:, 0] ** 2 + 4.0 * points[:, 1] ** 2),
        initial_design=[2.0, 1.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl.

    Parameters
    ----------
    initial : ArrayLike, optional
        Finite two-coordinate design vector or sample-major design matrix. The default
        contains one row, (-1.5, 1.5).

    Returns
    -------
    OptimizationProblem
        Bound-only squared-distance problem centered at (0.25, -0.5), with the supplied
        initial designs and bounds [-2, 2]**2.

    Notes
    -----
    The squared-distance objective has its unique minimum at (0.25, -0.5) inside [-2, 2]**2.
    """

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
    """Create a controlled one-dimensional local or population problem.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray] | None, optional
        Vectorized objective accepting shape (n_samples, 1) and returning one value per
        row. None selects x**2. The factory stores this callback without evaluating it.
    constraints : NonlinearConstraints | None, optional
        Optional nonlinear constraint provider; None adds no nonlinear constraints.

    Returns
    -------
    OptimizationProblem
        Scalar problem starting at zero in [-2, 2], with the selected objective and
        optional nonlinear constraints.

    Notes
    -----
    The scalar fixture uses [-2, 2] and start zero. Its default objective x**2 minimizes at
    zero.
    """
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_local_methods_reach_the_bounded_quadratic_minimum() -> None:
    """Every local method lowers the same bounded quadratic objective.

    Regression: Local methods must preserve bounded quadratic convergence and truthful evaluation
    history.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sum of squared distances has its unique minimum at the supplied center (0.25, -0.5).
    """

    cases: tuple[tuple[Callable[..., OptimizationResult], LocalOptions], ...] = (
        (steepest_descent, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (conjugate_gradient, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (quasi_newton, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
        (modified_newton, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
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
    """A blocked coordinate does not prevent descent in another dimension.

    Regression: A blocked bound coordinate must not prevent improvement along a free coordinate.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The constrained square in x minimizes at zero; the independent square in y minimizes at
    one.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Reject designs outside the declared simulation domain.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``(points[:, 0] + 1.0) ** 2 + (points[:, 1] - 1.0) ** 2``.

        Notes
        -----
        The finite domain is [0, 2]**2. Its constrained minimum is (0, 1), where the
        negative gradient points outside the lower x bound.
        """
        assert np.all(points >= 0.0) and np.all(points <= 2.0)
        return (points[:, 0] + 1.0) ** 2 + (points[:, 1] - 1.0) ** 2

    problem = OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [2.0, 2.0]))
    result = solver(problem)
    np.testing.assert_allclose(result.point, [0.0, 1.0], atol=2e-3)
    assert result.objective_value == pytest.approx(1.0, abs=1e-5)


def test_projected_direction_drops_only_the_outward_component_at_an_active_bound() -> None:
    """At the lower bound x = 0, the negative gradient (-2, -1) becomes (0, -1).

    Regression: Direction projection must remove only outward components at an active bound.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Projection keeps the feasible component, so one blocked coordinate cannot stop all
    descent. A quarter step then moves (0, 1) to (0, 0.75).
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
    """A quarter of the initial negative gradient moves (2, 1) to (1.5, 0).

    Regression: Gradient history must retain both actual endpoints and its starting derivative.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A quarter step along (-2, -4) moves (2, 1) to (1.5, 0), with objective 1.125.
    """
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
    """The exact bowl Hessian gives direction (-2, -1), distinct from its gradient.

    Regression: Modified Newton must solve with curvature rather than reuse the negative gradient.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The Hessian is positive definite, so the identity shift stays zero.
    """
    result = modified_newton(
        _bowl(),
        options=LocalOptions(max_iterations=1),
        gradient_function=_bowl_gradient,
        hessian_function=_bowl_hessian,
        line_search=_quarter_step,
    )
    record = result.history[0]
    assert_allclose(record.starting_point, [2.0, 1.0], atol=1e-12)
    assert_allclose(record.search_direction, [-2.0, -1.0], atol=1e-12)
    assert_allclose(record.point, [1.5, 0.75], atol=1e-12)
    assert_allclose(record.objective_value, 2.25, atol=1e-12)
    assert record.hessian_shift == 0.0


def test_conjugate_gradient_reports_a_non_descent_restart() -> None:
    """A caller-supplied negative beta produces ascent and restarts with the current gradient.

    Regression: A non-descent conjugate recurrence must restart and retain raw and effective
    coefficients.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    At (1.5, 0) the direction -(1.5, 0) - 100 * (-2, -4) ascends, so the descent fallback
    replaces it by -(1.5, 0). The record keeps the raw coefficient -100 and the effective
    coefficient zero. The first step also receives the raw value, computed against a zero
    previous projected gradient, and always uses the effective coefficient zero.
    """
    result = conjugate_gradient(
        _bowl(),
        options=LocalOptions(max_iterations=2),
        gradient_function=_bowl_gradient,
        line_search=_quarter_step,
        conjugacy_coefficient_function=lambda current, previous: -100.0,
    )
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
    """A newly blocked coordinate restarts the recurrence on the new free subspace.

    Regression: A changed blocked-coordinate set must restart conjugacy in the new free subspace.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The problem minimizes f = (x + 1)**2 + y**2 / 2 from (1, 1) in [0, 3] x [-3, 3].
    The first quarter step moves (1, 1) along -(4, 1) to the bound x = 0. There x is
    blocked, and the previous direction is not conjugate on the free y axis. The second
    direction is -pg = (0, -0.75).
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] + 1.0) ** 2 + 0.5 * points[:, 1] ** 2,
        [1.0, 1.0],
        [0.0, -3.0],
        [3.0, 3.0],
    )
    result = conjugate_gradient(
        problem,
        options=LocalOptions(max_iterations=2),
        gradient_function=lambda objective, point: np.array([2.0 * (point[0] + 1.0), point[1]]),
        line_search=_quarter_step,
    )
    record = result.history[1]
    assert_allclose(record.starting_point, [0.0, 0.75], atol=1e-12)
    assert record.restarted
    assert not record.descent_fallback
    assert record.effective_coefficient == 0.0
    assert_allclose(record.search_direction, [0.0, -0.75], atol=1e-12)


def test_conjugate_gradient_retains_a_descent_recurrence() -> None:
    """The second bowl step uses Fletcher--Reeves beta 2.25/20 without restarting.

    Regression: A valid conjugate descent recurrence must not be reset unnecessarily.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The Fletcher-Reeves coefficient 2.25/20 retains the previous direction and gives the
    stated second endpoint.
    """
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

    Regression: Direction normalization must not corrupt exact conjugate-gradient recurrence
    scaling.

    Parameters
    ----------
    normalize : bool
        Normalize only the line-search copy of each conjugate direction when true. Cases:
        ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    On a positive definite n-variable quadratic, exact conjugate-gradient steps reach the
    minimum within n steps in exact arithmetic. The Fletcher--Reeves recurrence uses the
    unscaled previous direction. Normalizing only the line-search copy preserves that
    recurrence and the resulting iterates.
    """
    curvature = np.diag([1.0, 10.0])

    def exact_step(
        objective: Callable[[FloatArray], float],
        start: FloatArray,
        direction: FloatArray,
        maximum_step: float,
        *,
        starting_value: float,
        directional_derivative: float,
    ) -> LineSearchResult:
        """Return the exact quadratic minimizer along the ray, alpha = -(g.d) / (d.H.d).

        Parameters
        ----------
        objective : Callable[[FloatArray], float]
            Scalar objective callback required by the line-search interface; unused here.
        start : FloatArray
            Finite length-two starting design for the quadratic with Hessian diag(1, 10).
        direction : FloatArray
            Finite search direction with the same width as the starting design.
        maximum_step : float
            Nonnegative feasible upper bound on the line multiplier; it can be infinite.
        starting_value : float
            Known value at the start of the line, passed by the solver; unused here.
        directional_derivative : float
            Known slope along the direction at the start, passed by the solver; unused here.

        Returns
        -------
        LineSearchResult
            Controlled accepted multiplier with no trial records and converged set to true.

        Notes
        -----
        The captured positive definite Hessian makes direction.T H direction positive for every
        nonzero direction. The feasible interval caps the exact multiplier.
        """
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
    """The coefficient is (|g_k| / |g_(k-1)|)**2, and a zero previous gradient gives zero.

    Regression: Fletcher-Reeves ratios must handle tiny, huge, and zero previous gradients without
    overflow.

    Parameters
    ----------
    current : list[float]
        Current gradient components used in the Fletcher-Reeves coefficient.
    previous : list[float]
        Previous gradient components; an all-zero vector requests coefficient zero.
    expected : float
        Independent expected result supplied by the parametrized case. Cases: ``0.25``,
        ``4.0``, ``0.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The ratio is dimensionless, so small gradient norms keep their conjugacy and components
    above 1e154 do not overflow.
    """
    coefficient = fletcher_reeves_coefficient(np.array(current), np.array(previous))
    assert coefficient == pytest.approx(expected, abs=1e-12)


def test_bfgs_history_distinguishes_initialization_from_a_curvature_update() -> None:
    """For x**2, the second step learns inverse curvature 1/2 and ends at 3/4.

    Regression: Quasi-Newton history must distinguish initialization from a learned curvature
    update.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    assert_allclose(record.inverse_hessian, [[0.5]], atol=1e-12)
    assert_allclose(record.starting_point, [1.0], atol=1e-12)
    assert_allclose(record.point, [0.75], atol=1e-12)


def test_bfgs_history_explains_a_skipped_zero_curvature_update() -> None:
    """A linear objective changes the point but not its gradient, so Broyden-Fletcher-Goldfarb-
    Shanno (BFGS) skips updating.

    Regression: Zero secant curvature must not trigger an invalid inverse-Hessian update.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    assert_allclose(record.inverse_hessian, [[1.0]], atol=1e-12)
    assert_allclose(record.point, [1.5], atol=1e-12)


def test_bfgs_stops_at_an_analytic_stationary_endpoint() -> None:
    """A completed step reaches the quadratic minimum and stops successfully.

    Regression: A newly stationary quasi-Newton endpoint must stop successfully.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    """A stronger quasi-Newton curvature guard changes accepted steps on a literal quadratic.

    Regression: The requested curvature guard must affect weak-curvature quasi-Newton updates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Sequential quadratic programming has no such guard: its damped update applies every step
    with positive model curvature (see test_point_differentiation.py).
    """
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
            options=LocalOptions(max_iterations=2, curvature_tolerance=tolerance),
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
    """The Hessian -1 of a caller callback gets the shift 1e-3 - (-1) = 1.001.

    Regression: Indefinite Hessians must receive a recorded shift that gives a descent direction.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The shifted value 0.001 is positive definite, so the Newton direction -g / 0.001
    descends. The normalized step stays inside the bounds and lowers x**2 from x = 0.75.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.75]),
        np.array([0.0]),
        np.array([1.0]),
    )
    shifted = modified_newton(
        problem,
        options=LocalOptions(max_iterations=1, normalize_direction=True),
        hessian_function=lambda _objective, point: -np.eye(point.size),
    )
    record = shifted.history[0]
    assert record.hessian_shift == pytest.approx(1.001, abs=1e-12)
    assert not record.descent_fallback
    assert_allclose(record.search_direction, [-1.0], atol=1e-12)
    assert bool(problem.bounds.contains(shifted.point)[0])
    assert shifted.objective_value < shifted.initial_objective_value


def test_modified_newton_rejects_a_hessian_of_wrong_width_or_asymmetry() -> None:
    """A caller-supplied Hessian with the wrong problem dimension is rejected.

    Regression: Wrong-sized or asymmetric derivative matrices must fail Hessian validation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The matrix [[2, 1], [0, 2]] is not a Hessian either: its asymmetry 1 exceeds 1e-8 times
    its largest entry 2.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [0.75], [0.0], [1.0]
    )
    with pytest.raises(ValueError, match="hessian_function"):
        modified_newton(
            problem,
            options=LocalOptions(max_iterations=1),
            hessian_function=lambda _objective, _point: np.eye(2),
        )
    with pytest.raises(ValueError, match="symmetric"):
        modified_newton(
            _bowl(),
            options=LocalOptions(max_iterations=1),
            gradient_function=_bowl_gradient,
            hessian_function=lambda _objective, _point: np.array([[2.0, 1.0], [0.0, 2.0]]),
        )


def test_modified_newton_with_equal_steps_uses_the_selected_gradient_stencil() -> None:
    """Equal gradient and Hessian steps keep the selected first-derivative stencil.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    For f = x**3 at x = 1 with the step h = 1e-4 inside [-2, 2], the central difference is
    ``3 + h**2 = 3.00000001`` and the forward difference ``3 + 3 h + h**2 = 3.00030001``. Equal
    steps let the three-point gradient come from the Hessian stencil. The two-point stencil
    must give its own forward difference, not the central value of that stencil.

    Regression: Prevent modified Newton from replacing a selected two-point gradient with the
    three-point gradient of the shared Hessian stencil.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 3, [1.0], [-2.0], [2.0]
    )
    expected = {"three-point": 3.00000001, "two-point": 3.00030001}
    for stencil, gradient in expected.items():
        result = modified_newton(
            problem,
            options=LocalOptions(
                first_derivative_stencil=stencil,
                gradient_step=1e-4,
                hessian_step=1e-4,
                max_iterations=1,
            ),
        )
        assert result.history[0].gradient[0] == pytest.approx(gradient, abs=1e-8)


@pytest.mark.parametrize("scale", [1.0, 1e-16, 1e-200, 1e150])
def test_positive_objective_scale_preserves_normalized_motion(scale: float) -> None:
    """Multiplying x squared by a positive constant preserves the normalized half-unit move.

    Regression: Positive objective scaling must not change normalized motion when stationarity
    stopping is disabled.

    Parameters
    ----------
    scale : float
        Positive coefficient of the objective scale*x**2 and its analytic gradient.
        Cases: ``1.0``, ``1e-16``, ``1e-200``, ``1e+150``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``gradient_tolerance=0`` disables tolerance-based stationarity stopping. With the
    default, an initial gradient norm below one uses the absolute threshold 1e-6. That
    threshold stops the small-scale cases at the start.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=1, normalize_direction=True, gradient_tolerance=0.0),
        gradient_function=lambda objective, point: 2.0 * scale * point,
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
            step_size=0.5, iterations=(), converged=True
        ),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value / scale == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_normalized_direction_has_unit_length_at_extreme_scales(scale: float) -> None:
    """The gradient scale * (3, 4) normalizes to the direction (-0.6, -0.8) at every scale.

    Regression: Gradient normalization must not overflow or underflow at extreme scales.

    Parameters
    ----------
    scale : float
        Positive multiplier of the linear objective 3*x + 4*y and its gradient (3, 4).
        Cases: ``1e-300``, ``1.0``, ``1e+300``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Scaling by the largest component before the norm avoids overflow and underflow. A half-
    unit step then moves (1, 1) to (0.7, 0.6). ``gradient_tolerance=0`` keeps the
    stationarity stop from ending the tiny scale at the start.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * (3.0 * points[:, 0] + 4.0 * points[:, 1]),
        [1.0, 1.0],
        [-2.0, -2.0],
        [2.0, 2.0],
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=1, normalize_direction=True, gradient_tolerance=0.0),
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
        (conjugate_gradient, LocalOptions(normalize_direction=True)),
        (quasi_newton, LocalOptions(normalize_direction=True)),
        (modified_newton, LocalOptions(normalize_direction=True)),
    ],
)
def test_accepted_unrepresentable_step_does_not_certify_convergence(
    solver: Callable[..., OptimizationResult], options: LocalOptions
) -> None:
    """A positive accepted multiplier that cannot change x=1 reports stalled coordinate
    progress.

    Regression: An accepted but unrepresentable displacement must not certify convergence.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.
    options : LocalOptions
        Method options supplied by this parametrized case; the configured stop or budget is
        part of the expected behavior.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
        line_search=lambda objective, point, direction, maximum, **known: LineSearchResult(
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
    """Evaluate the Rosenbrock function 100*(y - x**2)**2 + (1 - x)**2 for each design row.

    Parameters
    ----------
    points : FloatArray
        Sample-major numerical design rows with the width required by the controlled model.

    Returns
    -------
    FloatArray
        Numerical result ``100.0 * (points[:, 1] - points[:, 0] ** 2) ** 2 + (1.0 -
        points[:, 0]) ** 2``.

    Notes
    -----
    Finite two-coordinate rows define this polynomial. Its nonnegative squared terms vanish
    together only at (1, 1).
    """
    return 100.0 * (points[:, 1] - points[:, 0] ** 2) ** 2 + (1.0 - points[:, 0]) ** 2


def _rosenbrock_gradient(point: FloatArray) -> FloatArray:
    """Return the analytic Rosenbrock gradient at one design.

    Parameters
    ----------
    point : FloatArray
        One finite design vector; its width matches the controlled numerical model.

    Returns
    -------
    FloatArray
        Numerical result ``np.array([-400.0 * x * (y - x ** 2) - 2.0 * (1.0 - x), 200.0 * (y
        - x ** 2)])``.

    Notes
    -----
    Apply the chain rule to the two squared Rosenbrock terms. The input is one finite
    length-two design vector.
    """
    x, y = point
    return np.array([-400.0 * x * (y - x**2) - 2.0 * (1.0 - x), 200.0 * (y - x**2)])


@pytest.mark.parametrize("solver", [conjugate_gradient, quasi_newton])
@pytest.mark.parametrize("objective_tolerance", [1e-6, 1e-14])
def test_rosenbrock_success_requires_a_small_projected_gradient(
    solver: Callable[..., OptimizationResult], objective_tolerance: float
) -> None:
    """A small objective change alone does not certify the Rosenbrock minimum.

    Regression: Small Rosenbrock objective changes must not certify a nonstationary endpoint.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.
    objective_tolerance : float
        Objective-change stop tolerance; returned success still requires projected
        stationarity. Cases: ``1e-06``, ``1e-14``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    In the curved Rosenbrock valley, the objective can change little far from x* = (1, 1).
    Success therefore requires the projected gradient at the returned design to be within
    gradient_tolerance * max(1, ||pg_0||_inf); otherwise the stop is STALLED. No bound is
    active at the start (-1.2, 1), so pg_0 is the gradient (-215.6, -88). The default
    objective tolerance stops early, and a tight one reaches a certified minimum. The
    stationarity pass after the stop rule costs one gradient beyond the completed
    iterations.
    """
    lower, upper = np.array([-2.0, -2.0]), np.array([2.0, 2.0])
    start = np.array([-1.2, 1.0])
    problem = OptimizationProblem.from_bounds(_rosenbrock, start, lower, upper)
    options = LocalOptions(objective_tolerance=objective_tolerance)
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
    assert result.counts.gradient == result.n_iterations + 1


def test_rejected_small_scale_step_does_not_certify_convergence() -> None:
    """An unchanged tiny objective cannot turn a rejected line search into successful stopping.

    Regression: A rejected tiny-objective step must not pass an objective-change convergence test.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``gradient_tolerance=0`` keeps the nonzero gradient 2e-200 from passing the stationarity
    test, so only the rejected search decides the status.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e-200 * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(normalize_direction=True, gradient_tolerance=0.0),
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
    """A search that rejects its positive step leaves x = 1 and its value unchanged.

    Regression: A rejected positive line multiplier must not change the incumbent or consume its
    objective row.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The rejected multiplier 0.5 would move the design, but rejection supplies no accepted
    step. The solver keeps its current design and stops with NO_FEASIBLE_STEP. Exact
    derivative callbacks leave the initial evaluation as the only objective row, so no row
    is spent at the rejected design.
    """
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
    assert result.counts.objective == 1


@pytest.mark.parametrize("stationary", [True, False])
def test_stationary_and_bound_minima_stop_without_search(stationary: bool) -> None:
    """Exact stationarity and bound-blocked descent at the constrained minimum retain x=0.

    Regression: Stationary and bound-blocked minima must stop before line search.

    Parameters
    ----------
    stationary : bool
        Use an exact stationary start when true; otherwise use a bound-blocked descent
        minimum. Cases: ``True``, ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Both cases have zero projected gradient, so no feasible first-order descent direction
    exists.
    """
    shift = 0.0 if stationary else 1.0
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] + shift) ** 2, [0.0], [0.0], [2.0]
    )

    def unexpected_search(*args: Callable[[FloatArray], float] | FloatArray | float) -> NoReturn:
        """Reject a line search when no projected descent direction exists.

        Parameters
        ----------
        args : Callable[[FloatArray], float] | FloatArray | float
            Additional callback arguments accepted to exercise the injected interface.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        A zero projected gradient supplies no descent direction. This injected callback must
        never be reached.
        """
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
        (modified_newton, LocalOptions(normalize_direction=True)),
    ],
)
def test_gradient_methods_converge_without_a_step_at_a_stationary_start(
    solver: Callable[..., OptimizationResult], options: LocalOptions
) -> None:
    """At x = 0, the gradient of x**2 is zero, so no first-order descent direction exists.

    Regression: Normalizing a stationary zero direction must not create invalid values or a trial
    step.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.
    options : LocalOptions
        Method options supplied by this parametrized case; the configured stop or budget is
        part of the expected behavior.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    """Custom accepted steps remain within the bound-derived line interval.

    Regression: Custom accepted line steps must not escape their feasible multiplier interval.

    Parameters
    ----------
    step : float
        Intentionally invalid accepted line-search multiplier supplied by the case. Cases:
        ``-1.0``, ``np.inf``, ``100.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Accepted multipliers must be finite, nonnegative, and no larger than the bound-derived
    step limit.
    """
    with pytest.raises(ValueError, match="step_size"):
        steepest_descent(
            _bounded_problem(lambda points: (points[:, 0] - 1) ** 2),
            options=LocalOptions(max_iterations=1),
            line_search=lambda *args, **known: LineSearchResult(
                step_size=step, iterations=(), converged=True
            ),
        )


def test_newton_step_at_an_active_bound_solves_the_free_coordinate_system() -> None:
    """The reduced Newton step keeps the blocked coordinate and uses free curvature only.

    Regression: Blocked gradients must not contaminate the free-coordinate Newton system.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    For f = x**2 + x*y + y**2 + 2x at (0, 1) with x >= 0, the gradient is (3, 2), and x is
    blocked. The free system H_yy * d_y = -g_y gives d = (0, -1). The full solve gives
    (-4/3, -1/3), whose projection (0, -1/3) carries the blocked gradient into y.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (
            points[:, 0] ** 2 + points[:, 0] * points[:, 1] + points[:, 1] ** 2 + 2.0 * points[:, 0]
        ),
        [0.0, 1.0],
        [0.0, -3.0],
        [3.0, 3.0],
    )
    result = modified_newton(
        problem,
        options=LocalOptions(max_iterations=1),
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
    """The ray minimum x = 3 of (x - 3)**2 is reached without any finite bound.

    Regression: Infinite bounds must permit line-search bracketing of a finite minimum.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The infinite step limit leaves the first trial at the unit step, and bracketing expands
    from there, so no finite box is needed.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 3.0) ** 2, [0.0], [-np.inf], [np.inf]
    )
    result = solver(problem)
    assert result.success
    assert_allclose(result.point, [3.0], atol=1e-5)


def test_small_initial_projected_gradient_converges_before_any_step() -> None:
    """The start x = 1 of 1e-8 * x**2 on [0, 2] is accepted as stationary.

    Regression: A sufficiently small initial projected gradient must stop before attempting motion.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Its projected gradient 2e-8 lies below the threshold gradient_tolerance * max(1, 2e-8) =
    1e-6. Below an initial norm of one the threshold is absolute.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e-8 * points[:, 0] ** 2, [1.0], [0.0], [2.0]
    )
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
    """The last retained step remains reconstructible without its preceding record.

    Regression: Sparse local history must retain each step's actual origin and immutable derivative
    evidence.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The stored origin plus multiplier times direction reconstructs the retained endpoint
    without a preceding record.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 0.5 * points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-5.0],
        upper=[5.0],
    )
    # The analytic minimum is zero, but this finite run need not reach it.
    # Reconstruct each retained transition from its own origin and direction.
    options = LocalOptions(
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
    """A reduced local history preserves numerical results and full callback delivery.

    Regression: History decimation must not change solver results or omit callback observations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Retention stride limits saved records, while callbacks still observe every completed
    iteration.
    """
    from designoptpy.point.options import LocalOptions

    problem = OptimizationProblem(
        lambda points: np.sum((points - [0.3, 0.4]) ** 2, axis=1),
        [[1.0, 1.0]],
        Bounds([0.0, 0.0], [2.0, 2.0]),
    )
    observed: list[int] = []

    def observe(record: IterationRecord) -> bool:
        """Collect every completed iteration without requesting termination.

        Parameters
        ----------
        record : IterationRecord
            Current completed iteration record delivered to the stop callback.

        Returns
        -------
        bool
            False after appending the observed iteration, so optimization continues.

        Notes
        -----
        Return false so optimization continues. The local iteration log counts callback delivery
        independently of history retention.
        """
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
    """History limits and response or derivative settings preserve numerical results.

    Regression: Compact retention must not change endpoints, work counts, or completed iteration
    numbers.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Retention policies discard diagnostic payloads while the merit policy still evaluates
    the final objective consistently.
    """
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.9]], Bounds([0.0], [1.0]))

    def step(
        objective: Callable[[FloatArray], float],
        point: FloatArray,
        direction: FloatArray,
        maximum: float,
        *,
        starting_value: float,
        directional_derivative: float,
    ) -> LineSearchResult:
        """Provide controlled small accepted steps so a fixed work budget is used.

        Parameters
        ----------
        objective : Callable[[FloatArray], float]
            Scalar objective callback required by the line-search interface; unused here.
        point : FloatArray
            Scalar starting design vector; unused by this fixed-step callback.
        direction : FloatArray
            Scalar search direction vector; unused by this fixed-step callback.
        maximum : float
            Nonnegative feasible upper bound on the line multiplier.
        starting_value : float
            Known value at the start of the line, passed by the solver; unused here.
        directional_derivative : float
            Known slope along the direction at the start, passed by the solver; unused here.

        Returns
        -------
        LineSearchResult
            Controlled accepted multiplier with no trial records and converged set to true.

        Notes
        -----
        The literal multiplier 0.05 produces enough small accepted moves to compare five
        iterations under both retention policies.
        """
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
    """A custom line search receives the current value and gradient @ direction.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The bowl (x**2 + 4 y**2) / 2 has the analytic gradient (x, 4 y). Quasi-Newton passes its
    current scalar and the slope ``gradient @ direction`` to the search. Armijo backtracking
    then evaluates only its trials, so the objective rows are the initial row plus one row per
    trial record after the start record of each search.

    Regression: Prevent the line-search contract from dropping the known start value or slope,
    which made an Armijo search estimate a gradient and evaluate the start again.
    """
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
    ) -> LineSearchResult:
        """Record the known values with their exact counterparts and run Armijo backtracking.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Solver scalar of one design.
        point, direction : FloatArray
            Start and direction of the line, shape (2,).
        maximum_step : float
            Largest admissible multiplier.
        starting_value, directional_derivative : float
            Values that the solver passes for the start of the line.

        Returns
        -------
        LineSearchResult
            Result of the Armijo search.
        """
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
    trials = sum(
        len(record.line_search.iterations) - 1
        for record in result.history
        if record.line_search is not None
    )
    assert result.counts.objective == 1 + trials


def test_adaptive_initial_step_starts_from_the_previous_first_order_change() -> None:
    """Steepest descent starts each later search where the last step's slope predicts.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The quadratic 50 (x0**2 + 30 x1**2) has a steep gradient, so the fixed unit first trial is
    far too long and each default search contracts many times. With the option, the first
    trial of the second search is ``t_1 * (g_1 @ d_1) / (g_2 @ d_2)``, with the accepted step
    and the slopes of the retained records. The box is unbounded, so no step limit replaces the
    trial. Both runs reach the minimizer at the origin, and the adaptive run needs fewer
    objective rows.

    Regression: Prevent the adaptive first trial from using another rule, or from leaving the
    default fixed start unchanged.
    """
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
    expected = (
        first.step_size
        * float(first.gradient @ first.search_direction)
        / float(second.gradient @ second.search_direction)
    )
    assert second.line_search.iterations[1].step_size == pytest.approx(expected, rel=1e-12)


_REALMAX = float(np.finfo(np.float64).max)

# (previous, current, absolute tolerance, relative tolerance, expected decision)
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
    """The objective-change criterion returns the reference decision in both input orders.

    Parameters
    ----------
    previous, current : float
        Two successive objective values, also NaN, infinity, and the float64 maximum.
    absolute, relative : float
        Absolute and relative tolerances of the case.
    expected : bool
        Decision of ``|c - p| <= a + r * max(|c|, |p|)`` in exact arithmetic; False for a NaN
        or infinite value.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For ``1`` and ``3`` with ``a = r = 0.5`` the allowance equals the change ``2``, so equality
    passes. Opposite values at the float64 limit have the exact change ``2 * realmax``; the
    scaled rule compares ``2`` with ``a / realmax + r``, so ``r = 1.1`` fails and ``r = 2``
    passes. With ``r = 0`` the plain difference overflows to infinity, which exceeds every finite
    tolerance. The scaled cases give the same decision at every positive scale.

    Regression: a wrong scaled comparison, a false stop through ``inf <= inf``, or a default that
    silently becomes relative.
    """
    for first, second in ((previous, current), (current, previous)):
        decision = objective_change_within_tolerance(
            first, second, absolute_tolerance=absolute, relative_tolerance=relative
        )
        assert decision is expected


@pytest.mark.parametrize("name", ["absolute_tolerance", "relative_tolerance"])
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_objective_change_criterion_rejects_invalid_tolerances(name: str, value: float) -> None:
    """A negative, NaN, or infinite tolerance raises ValueError that names the tolerance.

    Parameters
    ----------
    name : str
        Keyword of the tolerance under test.
    value : float
        Invalid tolerance value.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A negative tolerance can never pass and an infinite one always passes, so both make the
    stop rule meaningless. The check runs before the observations are read.

    Regression: a tolerance that can never pass or always passes is accepted silently.
    """
    with pytest.raises(ValueError, match=f"{name} must be finite and nonnegative"):
        objective_change_within_tolerance(1.0, 1.0, **{name: value})


def test_relative_objective_tolerance_two_stops_after_the_first_step() -> None:
    """A relative objective tolerance of two stops a local and a constrained run after one step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    ``|c - p| <= |c| + |p| <= 2 * max(|c|, |p|)`` holds for every pair of values, so a relative
    tolerance of two stops each run at its first comparison. Steepest descent then runs its
    stationarity pass at a design that is not stationary and reports STALLED; the default run
    takes six iterations. Sequential linear programming stops at its first design, which is not
    yet the minimizer ``x = 2``, so the final check fails; the default run converges in seven
    iterations.

    Regression: the option is not wired into the local or constrained stop rules.
    """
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
    assert default_local.n_iterations == 6
    assert relative_local.n_iterations == 1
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
    assert default_slp.n_iterations == 7 and default_slp.success
    assert relative_slp.n_iterations == 1
    assert relative_slp.success is False


def test_final_projected_gradient_norm_belongs_to_the_returned_design() -> None:
    """The final projected-gradient norm is reported only for the returned design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Steepest descent on ``(x - 1)**2`` converges, so its last gradient belongs to the returned
    design and its norm passes the stationarity test. With one permitted iteration and
    ``objective_tolerance=0`` the run on ``(x0 - 1)**2 + 10 (x1 + 2)**2`` ends with
    MAX_ITERATIONS after a moving step and no new gradient, so the norm is unavailable. Thin
    history and no retained derivatives or line searches give the same norm as the default run.

    Regression: a stale norm reported for a moved design, or a norm that depends on retention.
    """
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
    assert moved.status is OptimizationStatus.MAX_ITERATIONS
    assert moved.projected_gradient_norm is None

    default = steepest_descent(two_variables)
    lean = steepest_descent(
        two_variables,
        options=LocalOptions(history_limit=1, retain_derivatives=False, retain_line_search=False),
    )
    assert default.projected_gradient_norm is not None
    assert lean.projected_gradient_norm == default.projected_gradient_norm
