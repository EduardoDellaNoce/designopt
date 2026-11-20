# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check trust-region and limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) optimization.

Analytic quadratic steps compare predicted and actual objective reduction.
Negative curvature, poor models, and active bounds exercise step rejection and descent safeguards.
Secant pairs expose inverse-curvature learning without requiring a particular intermediate
trajectory.
Callbacks and independent counters check sparse retention and actual evaluation work.
A narrow box and infinite bounds check the shared projected-gradient stationarity test and the
outward infinite bounds of the local methods.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import LocalOptions
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designoptpy.point.methods.modified_newton import modified_newton
from designoptpy.point.methods.trust_region import TrustRegionOptions, trust_region
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import GradientOptimizationResult, OptimizationStatus


def _anisotropic_bowl() -> OptimizationProblem:
    """Return a positive definite bowl with minimizer at the origin.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The objective is (x0**2 + 4*x1**2)/2 on [-5, 5] in each coordinate, from (2, 1).
    Its positive diagonal Hessian gives the unique minimizer (0, 0).
    """
    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] ** 2 + 4 * points[:, 1] ** 2) / 2,
        initial_design=[2.0, 1.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


def test_trust_region_exact_quadratic_step_and_model_agreement() -> None:
    """An unconstrained Newton step solves a quadratic and predicts its decrease.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    An exact quadratic model predicts the same reduction as the actual objective.

    Regression: Prevent wrong Newton steps or inconsistent exact quadratic reductions.
    """
    result = trust_region(
        _anisotropic_bowl(),
        options=TrustRegionOptions(initial_radius=5.0, max_iterations=1, cg_tolerance=1e-8),
        gradient_function=lambda scalar, point: point * [1.0, 4.0],
        hessian_function=lambda scalar, point: np.diag([1.0, 4.0]),
    )
    assert result.success
    assert_allclose(result.point, [0.0, 0.0], atol=1e-12)
    record = result.history[0]
    assert_allclose(record.starting_point, [2.0, 1.0], atol=1e-12)
    assert_allclose(record.gradient, [2.0, 4.0], atol=1e-12)
    assert_allclose(record.search_direction, [-2.0, -1.0], atol=1e-12)
    assert record.predicted_reduction == pytest.approx(4.0)
    assert record.actual_reduction == pytest.approx(4.0)
    assert record.reduction_ratio == pytest.approx(1.0)


def test_trust_region_negative_curvature_uses_radius_boundary() -> None:
    """A concave model follows descent to the trust boundary instead of solving uphill.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Along negative curvature, the bounded quadratic subproblem prefers a boundary
    step.

    Regression: Prevent negative curvature from producing an uphill interior Newton step.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: -(points[:, 0] ** 2) / 2,
        initial_design=[1.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = trust_region(
        problem,
        options=TrustRegionOptions(initial_radius=0.5, max_iterations=1),
        gradient_function=lambda scalar, point: -point,
        hessian_function=lambda scalar, point: np.array([[-1.0]]),
    )
    record = result.history[0]
    assert record.cg_stop_reason == "negative_curvature"
    assert record.step_accepted
    assert_allclose(record.point, [1.5], atol=1e-12)
    assert record.next_trust_radius == pytest.approx(1.0)


def test_trust_region_rejects_bad_model_without_false_convergence() -> None:
    """A quartic rejects a locally plausible large step and keeps the old point.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A poor ratio of actual to predicted reduction rejects the trial and reduces the
    trust radius.

    Regression: Prevent worsening trials from replacing accepted points or claiming convergence.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 4 / 4 - points[:, 0] ** 2 / 2,
        initial_design=[0.1],
        lower=[-5.0],
        upper=[5.0],
    )
    result = trust_region(
        problem,
        options=TrustRegionOptions(initial_radius=3.0, max_iterations=1),
        gradient_function=lambda scalar, point: point**3 - point,
        hessian_function=lambda scalar, point: np.diag(3 * point**2 - 1),
    )
    record = result.history[0]
    assert not record.step_accepted
    assert record.actual_reduction < 0.0
    assert record.predicted_reduction > 0.0
    assert record.next_trust_radius < record.trust_radius
    assert_allclose(result.point, [0.1], atol=1e-12)
    assert result.status is OptimizationStatus.MAX_ITERATIONS


def test_trust_region_reuses_the_hessian_after_a_rejected_trial() -> None:
    """A rejected trial keeps the design, so the next trial reuses its Hessian.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The quartic x**4/4 - x**2/2 from x = 0.1 with radius 3 rejects the first trial
    (the model predicts a decrease, the objective increases). The second trial, with
    a smaller radius, starts from the same design and reuses the Hessian. The
    Hessian is computed once at the start and once after each accepted step that
    another trial follows: accepted steps + 1.

    Regression: Prevent rejected trials from recomputing an unchanged Hessian.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 4 / 4 - points[:, 0] ** 2 / 2,
        initial_design=[0.1],
        lower=[-5.0],
        upper=[5.0],
    )
    hessian_points: list[FloatArray] = []

    def hessian(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Return the exact quartic Hessian and record where it was requested.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Scalar objective callback required by the derivative or line-search
            interface; analytic fixtures do not call it.
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        FloatArray
            Exact hessian, shape (1, 1), given by ``np.diag(3 * point ** 2 - 1)``.

        Notes
        -----
        For f(x) = x**4/4 - x**2/2, two differentiations give 3*x**2 - 1. Recording a
        copy distinguishes derivative calls without aliasing solver storage.
        """
        hessian_points.append(point.copy())
        return np.diag(3 * point**2 - 1)

    result = trust_region(
        problem,
        options=TrustRegionOptions(initial_radius=3.0, max_iterations=3),
        gradient_function=lambda scalar, point: point**3 - point,
        hessian_function=hessian,
    )
    accepted = [record.step_accepted for record in result.history]
    assert len(accepted) == 3
    assert not accepted[0]
    assert_allclose(result.history[1].starting_point, result.history[0].starting_point)
    assert_allclose(result.history[1].hessian, result.history[0].hessian)
    assert len(hessian_points) == result.counts.hessian == 1 + sum(accepted[:-1])
    assert len(hessian_points) < result.n_iterations


def test_trust_region_cauchy_safeguard_recovers_from_bound_truncation() -> None:
    """A Newton displacement blocked at a bound is replaced by feasible descent.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For the positive definite matrix [[2, 3], [3, 5]] and gradient (1, 2), the
    Newton direction (1, -1) is blocked at x0 = 0. The negative gradient still
    offers feasible decrease.

    Regression: Prevent bound truncation from suppressing an available Cauchy descent step.
    """
    # Hessian [[2,3],[3,5]] is positive definite.
    # For g=(1,2), the Newton direction is (1,-1). At x=0, its x component is blocked; -g remains
    # feasible.
    matrix = np.array([[2.0, 3.0], [3.0, 5.0]])
    linear = np.array([1.0, 2.0])
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points @ matrix) * points, axis=1) / 2 + points @ linear,
        initial_design=[0.0, 0.0],
        lower=[-5.0, -5.0],
        upper=[0.0, 5.0],
    )
    result = trust_region(
        problem,
        options=TrustRegionOptions(initial_radius=3.0, max_iterations=1, cg_tolerance=1e-8),
        gradient_function=lambda scalar, point: matrix @ point + linear,
        hessian_function=lambda scalar, point: matrix,
    )
    assert result.history[0].used_cauchy_step
    assert result.objective_value < result.initial_objective_value
    assert np.all(result.point <= problem.bounds.upper)


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_local_methods_reach_interior_minimum_numerically(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """Default finite differences solve a smooth anisotropic bowl.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The bowl has Hessian diag(1, 4), so its unique interior minimizer is the origin.
    Accepted descent steps must not increase this smooth objective.

    Regression: Prevent numerical derivatives from losing the bowl optimum or monotone descent.
    """
    result = solver(_anisotropic_bowl())
    assert result.success
    assert_allclose(result.point, [0.0, 0.0], atol=2e-5)
    assert np.all(np.diff(result.objective_history) <= 1e-12)


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_local_methods_handle_active_and_fixed_coordinates(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """Bound-aware derivatives never probe outside a box containing a fixed axis.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Clipping the unconstrained minimum (3, 1, 0) to [0, 1] x [-2, 2] x {2} gives (1,
    1, 2). Fixed coordinates have no admissible derivative perturbation.

    Regression: Prevent active bounds from causing invalid probes or wrong callback counts.
    """
    sampled = []

    def objective(points: FloatArray) -> FloatArray:
        """Record callback inputs and return a bowl whose first minimum is out of bounds.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 3), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            One output row per input design. The values are ``(points[:, 0] - 3) ** 2 +
            (points[:, 1] - 1) ** 2 + points[:, 2] ** 2``.

        Notes
        -----
        The domain is [0, 1] x [-2, 2] x {2}. Projection of the unconstrained minimizer
        (3, 1, 0) gives the unique box minimizer (1, 1, 2).
        """
        sampled.extend(points.copy())
        return (points[:, 0] - 3) ** 2 + (points[:, 1] - 1) ** 2 + points[:, 2] ** 2

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.0, -1.0, 2.0],
        lower=[0.0, -2.0, 2.0],
        upper=[1.0, 2.0, 2.0],
    )
    result = solver(problem)
    assert result.success
    assert_allclose(result.point, [1.0, 1.0, 2.0], atol=2e-5)
    assert np.all(np.asarray(sampled) >= problem.bounds.lower)
    assert np.all(np.asarray(sampled) <= problem.bounds.upper)
    assert result.counts.objective == len(sampled)


def test_lbfgs_two_loop_step_matches_hand_computed_one_dimensional_secant() -> None:
    """The first guarded pair learns inverse curvature 1/3 on a scalar quadratic.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    On 1.5*x**2, the secant inverse curvature is 1/3. The first displacement gives
    s*y = 27; the next two-loop direction then reaches zero exactly.

    Regression: Prevent the two-loop recursion from losing the scalar secant inverse curvature.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 1.5 * points[:, 0] ** 2,
        initial_design=[2.0],
        lower=[-10.0],
        upper=[10.0],
    )
    result = limited_memory_bfgs(
        problem,
        gradient_function=lambda scalar, point: 3 * point,
        options=LimitedMemoryBFGSOptions(max_iterations=2),
    )
    first, second = result.history
    assert_allclose(first.point, [-1.0], atol=1e-12)
    assert first.curvature == pytest.approx(27.0)
    assert first.update_applied
    assert second.initial_inverse_scale == pytest.approx(1 / 3)
    assert_allclose(second.search_direction, [1.0], atol=1e-12)
    assert result.success
    assert_allclose(result.point, [0.0], atol=1e-12)


def test_lbfgs_negative_curvature_pair_is_skipped() -> None:
    """A decreasing concave step is usable even though its curvature pair is rejected.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The curvature guard prevents a secant pair from creating an invalid inverse-
    curvature approximation.

    Regression: Prevent negative-curvature secant pairs from entering limited memory.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: -(points[:, 0] ** 2) / 2,
        initial_design=[1.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = limited_memory_bfgs(
        problem,
        options=LimitedMemoryBFGSOptions(max_iterations=1),
        gradient_function=lambda scalar, point: -point,
    )
    record = result.history[0]
    assert record.curvature < 0.0
    assert not record.update_applied
    assert record.next_memory_size == 0
    assert result.objective_value < result.initial_objective_value


def test_lbfgs_memory_is_bounded_and_arrays_are_immutable() -> None:
    """Stored secant pairs respect the requested budget and cannot mutate the result.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A memory cap bounds stored secant pairs, not the number of completed iterations.
    Read-only retained arrays keep later caller edits from changing diagnostic
    evidence.

    Regression: Prevent memory growth beyond its cap or mutation of retained secant evidence.
    """
    result = limited_memory_bfgs(
        _anisotropic_bowl(),
        options=LimitedMemoryBFGSOptions(memory_size=1),
        gradient_function=lambda scalar, point: point * [1.0, 4.0],
    )
    assert result.success
    assert any(record.memory_steps.size for record in result.history)
    for record in result.history:
        assert record.next_memory_size <= 1
        assert record.memory_steps.shape[0] <= 1
    populated = next(record for record in result.history if record.memory_steps.size)
    with pytest.raises(ValueError):
        populated.memory_steps[0, 0] = 99
    with pytest.raises(ValueError):
        result.point[0] = 99


def test_lbfgs_failed_armijo_search_does_not_report_convergence() -> None:
    """A single oversized steepest-descent trial fails and preserves the starting
    point.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For 50*x**2 at one, the initial steepest direction is -100. A single unit-length
    trial is too large, so failed Armijo search must keep the evaluated start.

    Regression: Prevent exhausted Armijo trials from moving the design or claiming convergence.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 50 * points[:, 0] ** 2,
        initial_design=[1.0],
        lower=[-1000.0],
        upper=[1000.0],
    )
    result = limited_memory_bfgs(
        problem,
        options=LimitedMemoryBFGSOptions(max_line_search_iterations=1),
        gradient_function=lambda scalar, point: 100 * point,
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert_allclose(result.point, [1.0], atol=1e-12)
    assert not result.history[0].line_search.converged
    assert result.history[0].curvature is None


@pytest.mark.parametrize(
    "solver, options_type",
    [
        (trust_region, TrustRegionOptions),
        (limited_memory_bfgs, LimitedMemoryBFGSOptions),
    ],
)
def test_zero_budget_returns_evaluated_start_without_derivative_work(
    solver: Callable[..., GradientOptimizationResult],
    options_type: type[TrustRegionOptions] | type[LimitedMemoryBFGSOptions],
) -> None:
    """A zero iteration budget returns the evaluated initial objective without
    derivative work.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.
    options_type : type[TrustRegionOptions] | type[LimitedMemoryBFGSOptions]
        Options class matched to the selected solver family. Cases:
        ``TrustRegionOptions``, ``LimitedMemoryBFGSOptions``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The start (2, 1) has bowl value four. A zero iteration cap requests that
    evaluated start without a stationarity computation.

    Regression: Prevent zero iterations from doing gradient work or losing the start value.
    """
    result = solver(_anisotropic_bowl(), options=options_type(max_iterations=0))
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.objective_value == pytest.approx(4.0)
    assert result.n_iterations == 0
    assert result.counts.gradient == 0


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_stationary_but_infeasible_point_is_not_success(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """Stationarity of an unpenalized objective does not imply constraint feasibility.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Success requires constraint feasibility as well as objective stationarity. Here,
    stationarity means the unpenalized objective has no first-order decrease within
    the box.

    Regression: Prevent objective stationarity from certifying a constraint-violating design.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(inequality=lambda points: 1 - points[:, 0]),
    )
    result = solver(problem, gradient_function=lambda scalar, point: 2 * point)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_final_feasibility_honors_problem_constraint_tolerance(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """A violation below the default tolerance still fails stricter problem
    requirements.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Final feasibility uses the problem tolerance rather than a looser default.

    Regression: Prevent final qualification from loosening the problem's constraint tolerance.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: np.full(points.shape[0], 1e-8),
            tolerance=1e-10,
        ),
    )
    result = solver(problem, gradient_function=lambda scalar, point: 2 * point)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success


@pytest.mark.parametrize(
    "options_type, keyword, value",
    [
        (TrustRegionOptions, "initial_radius", 0.0),
        (TrustRegionOptions, "cg_tolerance", 1.0),
        (TrustRegionOptions, "acceptance_threshold", np.nan),
        (LimitedMemoryBFGSOptions, "memory_size", 0),
        (LimitedMemoryBFGSOptions, "sufficient_decrease_fraction", 1.0),
        (LimitedMemoryBFGSOptions, "step_contraction_factor", np.nan),
    ],
)
def test_trust_region_and_lbfgs_options_reject_invalid_controls(
    options_type: type[TrustRegionOptions] | type[LimitedMemoryBFGSOptions],
    keyword: str,
    value: float,
) -> None:
    """Invalid radii, memory sizes, and search fractions fail before optimization.

    Parameters
    ----------
    options_type : type[TrustRegionOptions] | type[LimitedMemoryBFGSOptions]
        Options class matched to the selected solver family. Cases:
        ``TrustRegionOptions``, ``LimitedMemoryBFGSOptions``.
    keyword : str
        Invalid options field whose name must appear in the validation error. Cases:
        ``'initial_radius'``, ``'cg_tolerance'``, ``'acceptance_threshold'``,
        ``'memory_size'``, ``'sufficient_decrease_fraction'``,
        ``'step_contraction_factor'``.
    value : float
        Deliberately invalid control from the parameter table, rather than a
        supported numerical input. Cases: ``0.0``, ``1.0``, ``np.nan``, ``0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Radii and memory sizes must be positive. Acceptance and decrease/contraction
    fractions must lie in their documented open intervals; NaN defines no
    comparison.

    Regression: Prevent invalid radii, memory sizes, or search fractions from reaching optimization.
    """
    with pytest.raises(ValueError, match=keyword):
        options_type(**{keyword: value})


def test_trust_region_rejects_nonsymmetric_hessian() -> None:
    """An asymmetric analytic matrix cannot define the stated quadratic model.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Only a symmetric matrix represents the Hessian of the stated smooth scalar
    quadratic model. An asymmetric provider must fail before model use.

    Regression: Prevent an asymmetric Hessian from defining a purported symmetric quadratic model.
    """
    with pytest.raises(ValueError, match="hessian_function"):
        trust_region(
            _anisotropic_bowl(),
            hessian_function=lambda scalar, point: np.array([[1.0, 2.0], [0.0, 1.0]]),
        )


def test_trust_region_radius_exhaustion_keeps_last_accepted_point() -> None:
    """A rejected trial exhausting the allowed radius is a failed step, not
    convergence.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The quartic rejects the radius-three trial from 0.1. Shrinking below the
    permitted radius supplies no accepted replacement and is a failed-step status.

    Regression: Prevent radius exhaustion from returning rejected points or mutable evidence.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 4 / 4 - points[:, 0] ** 2 / 2,
        initial_design=[0.1],
        lower=[-5.0],
        upper=[5.0],
    )
    result = trust_region(
        problem,
        options=TrustRegionOptions(initial_radius=3.0, minimum_radius=1.0),
        gradient_function=lambda scalar, point: point**3 - point,
        hessian_function=lambda scalar, point: np.diag(3 * point**2 - 1),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert_allclose(result.point, [0.1], atol=1e-12)
    with pytest.raises(ValueError):
        result.history[0].hessian[0, 0] = 99
    with pytest.raises(ValueError):
        result.history[0].search_direction[0] = 99


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_local_accounting_includes_all_callbacks_and_final_gradient(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """Counters match observable callback work, including separate constraints and
    probes.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Independent counters observe each model row and derivative request. The final
    gradient must describe the returned point, including after the accepted final
    step.

    Regression: Prevent local counts from omitting callbacks or the final gradient.
    """
    objective_batches: list[int] = []
    constraint_batches: list[int] = []
    gradients: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and batches for a one-dimensional bowl.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 1) ** 2``, with one output row per input
            design.

        Notes
        -----
        The nonnegative square has minimum zero at x = 1. Batch lengths measure actual
        model rows independently of solver accounting.
        """
        objective_batches.append(len(points))
        return (points[:, 0] - 1) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count an inequality callback whose feasible region contains the optimum.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``-points[:, 0]``, with one output row per input design.

        Notes
        -----
        The inequality -x <= 0 permits x >= 0, including the objective minimizer one.
        """
        constraint_batches.append(len(points))
        return -points[:, 0]

    def equality(points: FloatArray) -> FloatArray:
        """Count a separate equality callback that holds at the optimum.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, 0] - 1``, with one output row per input design.

        Notes
        -----
        The equality x - 1 = 0 fixes the same design as the objective minimum. Its
        callback runs separately from the inequality.
        """
        constraint_batches.append(len(points))
        return points[:, 0] - 1

    def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Expose derivative evaluations while supplying the exact bowl gradient.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Scalar objective callback required by the derivative or line-search
            interface; analytic fixtures do not call it.
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        FloatArray
            Exact gradient, shape (1,), given by ``2 * (point - 1)``.

        Notes
        -----
        Differentiating (x - 1)**2 gives 2*(x - 1). The final recorded query must equal
        the returned design.
        """
        gradients.append(point.copy())
        return 2 * (point - 1)

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(inequality=inequality, equality=equality),
    )
    result = solver(problem, gradient_function=gradient)
    assert result.success
    assert result.counts.objective == sum(objective_batches)
    assert result.counts.objective_batches == len(objective_batches)
    assert result.counts.constraints == sum(constraint_batches)
    assert result.counts.constraint_batches == len(constraint_batches)
    assert result.counts.gradient == len(gradients)
    assert_allclose(gradients[-1], result.point, atol=1e-12)


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_near_active_bound_does_not_block_other_coordinates(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """One-unit in the last place (ULP) bound distances cannot shorten every remaining
    descent component.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first coordinate is one floating-point spacing below its upper face. Holding
    only that rounded motion permits the second-coordinate quadratic to reach zero.

    Regression: Prevent one rounded bound distance from blocking other descent coordinates.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 10.0 - points[:, 0] + 0.5 * points[:, 1] ** 2,
        initial_design=[np.nextafter(1.0, 0.0), 1.0],
        lower=[-1.0, -2.0],
        upper=[1.0, 2.0],
    )
    result = solver(
        problem,
        gradient_function=lambda scalar, point: np.array([-1.0, point[1]]),
    )
    assert result.success
    assert_allclose(result.point, [1.0, 0.0], atol=1e-6)
    assert result.objective_value == pytest.approx(9.0)


def test_lbfgs_reaches_the_free_optimum_with_two_active_bounds() -> None:
    """A convex quadratic with two active bounds reaches its remaining free optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At the constrained optimum, two gradient components point outside their active
    bounds. Their blocked status must leave the remaining coordinate free to reach
    its own minimum.

    Regression: Prevent two active bounds from blocking the remaining free optimum.
    """
    matrix = np.array(
        [
            [5.963199939158404, 1.0425534605420075, 1.5847440168770557],
            [1.0425534605420075, 1.113793419299316, 0.8697898681003247],
            [1.5847440168770557, 0.8697898681003247, 1.0537081067526441],
        ]
    )
    linear = np.array([0.09007172458429039, -2.4783745037141527, 2.7865904500698706])
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points @ matrix) * points, axis=1) / 2 + points @ linear,
        initial_design=[0.258898572269858, -0.3523787090917081, 0.4131446302398518],
        lower=[-1.0, -1.0, -1.0],
        upper=[1.0, 1.0, 1.0],
    )
    result = limited_memory_bfgs(
        problem,
        gradient_function=lambda scalar, point: matrix @ point + linear,
    )
    assert result.success
    # Fix y=1 and z=-1. Differentiate the scalar quadratic in x to calculate this optimum.
    # The other gradient signs satisfy the Karush-Kuhn-Tucker (KKT) bound conditions.
    assert_allclose(result.point, [0.075817975082476, 1.0, -1.0], atol=1e-6)
    assert np.all(np.diff(result.objective_history) <= 1e-12)
    for record in result.history:
        assert_allclose(
            record.point,
            np.clip(record.starting_point + record.step_size * record.search_direction, -1, 1),
            atol=1e-12,
        )


def test_lbfgs_retries_steepest_descent_after_a_rejected_memory_search() -> None:
    """A rejected memory-based search clears the pairs, and one projected-gradient
    search follows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    On ``sqrt(1 + x**2)`` from x = 3 with one trial per search, the first unit step
    along ``-g(3) = -3 / sqrt(10)`` is accepted. The function flattens away from
    zero, so the stored pair gives the inverse curvature ``s / y``, about 19. Its
    direction reaches the bound -5 at the first trial, where the value rises, so
    that search is rejected. The retry along the negative gradient is accepted at
    the unit step.

    Regression: Prevent failed memory searches from suppressing steepest-descent recovery.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sqrt(1.0 + points[:, 0] ** 2),
        initial_design=[3.0],
        lower=[-5.0],
        upper=[5.0],
    )
    result = limited_memory_bfgs(
        problem,
        options=LimitedMemoryBFGSOptions(max_iterations=2, max_line_search_iterations=1),
        gradient_function=lambda scalar, point: point / np.sqrt(1.0 + point**2),
    )
    first, second = result.history
    assert first.update_applied
    assert second.memory_reset
    assert second.discarded_line_search is not None
    assert not second.discarded_line_search.converged
    assert second.discarded_search_direction is not None
    assert second.discarded_search_direction[0] < -10.0
    assert second.memory_steps.shape == (0, 1)
    assert second.line_search.converged
    assert_allclose(second.point, second.starting_point - second.gradient, atol=1e-12)


@pytest.mark.parametrize(
    "solver",
    [
        partial(trust_region, hessian_function=lambda scalar, point: np.zeros((1, 1))),
        limited_memory_bfgs,
    ],
    ids=["trust_region", "limited_memory_bfgs"],
)
def test_narrow_box_start_is_certified_only_at_the_box_minimizer(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """A box narrower than the tolerance cannot certify a design with gradient one.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``partial(trust_region, hessian_function=lambda
        scalar, point: np.zeros((1, 1)))``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    ``-x`` on ``[0, 1e-8]`` from ``2.5e-9`` has the projected gradient one until x
    reaches the upper bound. The former mapping ``x - clip(x - g)`` was ``7.5e-9``
    there and passed the absolute tolerance ``1e-6`` at the start. The projected-
    gradient test passes only at the bound, where the component is blocked.

    Regression: Prevent narrow box widths from falsely certifying a nonzero projected gradient.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: -points[:, 0],
        initial_design=[2.5e-9],
        lower=[0.0],
        upper=[1e-8],
    )
    result = solver(problem, gradient_function=lambda scalar, point: np.array([-1.0]))
    assert result.success
    assert result.n_iterations >= 1
    assert_allclose(result.point, [1e-8], atol=0.0)


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_local_methods_accept_outward_infinite_bounds(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """Both methods solve an unbounded bowl; the radius or the unit first trial limits
    each step.

    Parameters
    ----------
    solver : Callable[..., GradientOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``trust_region``, ``limited_memory_bfgs``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The squared distance to (3, -1) has a finite minimum without finite box faces. A
    trust radius or bounded line-search trial can still limit each individual step.

    Regression: Prevent outward infinite bounds from breaking otherwise finite local descent steps.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 3.0) ** 2 + (points[:, 1] + 1.0) ** 2,
        initial_design=[0.0, 0.0],
        lower=[-np.inf, -np.inf],
        upper=[np.inf, np.inf],
    )
    result = solver(
        problem,
        gradient_function=lambda scalar, point: 2.0 * (point - np.array([3.0, -1.0])),
    )
    assert result.success
    assert_allclose(result.point, [3.0, -1.0], atol=1e-6)


def test_lbfgs_retention_switches_keep_the_run_and_drop_the_record_arrays() -> None:
    """Retention switches of L-BFGS change the records only.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The Rosenbrock function in four variables needs several stored pairs. Retention decides
    only what the records copy, so the designs, values, counts, and statuses are the same. With
    the switches off, the records hold empty derivative arrays, no line search, and no
    decomposition record.

    Regression: Prevent the L-BFGS retention switches from changing the solver arithmetic or
    from keeping copies of the curvature memory in every record.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: np.sum(
            100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2, axis=1
        ),
        initial_design=np.full(4, -0.5),
        lower=np.full(4, -2.0),
        upper=np.full(4, 2.0),
    )
    full = limited_memory_bfgs(problem)
    lean = limited_memory_bfgs(
        problem,
        options=LimitedMemoryBFGSOptions(
            retain_derivatives=False, retain_line_search=False, retain_evaluations=False
        ),
    )
    assert full.status is lean.status is OptimizationStatus.CONVERGED
    assert np.array_equal(full.point, lean.point)
    assert full.counts == lean.counts
    assert len(full.history) == len(lean.history)
    assert any(record.memory_steps.shape[0] > 1 for record in full.history)
    for full_record, lean_record in zip(full.history, lean.history, strict=True):
        assert np.array_equal(full_record.point, lean_record.point)
        assert full_record.initial_inverse_scale == lean_record.initial_inverse_scale
        assert lean_record.memory_steps.size == lean_record.memory_gradient_changes.size == 0
        assert lean_record.gradient.size == lean_record.search_direction.size == 0
        assert lean_record.line_search is None
        assert lean_record.evaluation is None


@pytest.mark.parametrize("method", ["modified_newton", "trust_region"])
def test_hessian_from_gradient_differences_costs_no_objective_rows(method: str) -> None:
    """A Hessian from differences of a supplied gradient uses gradient calls only.

    Parameters
    ----------
    method : str
        Newton-type solver of the case: ``"modified_newton"`` or ``"trust_region"``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The quadratic x0**2 + 3 x0 x1 + 4 x1**2 has the Hessian [[2, 3], [3, 8]]. Differences of its
    exact gradient (2 x0 + 3 x1, 3 x0 + 8 x1) recover that matrix to rounding, with two gradient
    calls per variable. The run then makes the objective rows of a run with the exact Hessian
    callback: the start and the trial designs, no Hessian stencil. The option without a
    gradient callback is an input error.

    Regression: Prevent the gradient-difference Hessian from using objective rows, from losing
    symmetry, or from accepting a run without a gradient callback.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2 + 3.0 * x[:, 0] * x[:, 1] + 4.0 * x[:, 1] ** 2,
        initial_design=[1.0, -2.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )
    calls = 0

    def gradient(_scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Count one call and return the exact gradient of the quadratic.

        Parameters
        ----------
        _scalar : Callable[[FloatArray], float]
            Solver scalar; unused, because the gradient is analytic.
        x : FloatArray
            Design, shape (2,).

        Returns
        -------
        FloatArray
            ``(2 x0 + 3 x1, 3 x0 + 8 x1)``.
        """
        nonlocal calls
        calls += 1
        return np.array([2.0 * x[0] + 3.0 * x[1], 3.0 * x[0] + 8.0 * x[1]])

    def exact_hessian(_scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Return the exact Hessian of the quadratic.

        Parameters
        ----------
        _scalar : Callable[[FloatArray], float]
            Solver scalar; unused.
        x : FloatArray
            Design, shape (2,); unused, because the Hessian is constant.

        Returns
        -------
        FloatArray
            ``[[2, 3], [3, 8]]``.
        """
        return np.array([[2.0, 3.0], [3.0, 8.0]])

    if method == "modified_newton":
        result = modified_newton(
            problem, options=LocalOptions(hessian_from_gradient=True), gradient_function=gradient
        )
        gradient_calls = calls
        exact = modified_newton(problem, gradient_function=gradient, hessian_function=exact_hessian)
        with pytest.raises(ValueError, match="hessian_from_gradient requires"):
            modified_newton(problem, options=LocalOptions(hessian_from_gradient=True))
    else:
        result = trust_region(
            problem,
            options=TrustRegionOptions(hessian_from_gradient=True),
            gradient_function=gradient,
        )
        gradient_calls = calls
        exact = trust_region(problem, gradient_function=gradient, hessian_function=exact_hessian)
        with pytest.raises(ValueError, match="hessian_from_gradient requires"):
            trust_region(problem, options=TrustRegionOptions(hessian_from_gradient=True))
    assert result.success
    assert_allclose(result.point, [0.0, 0.0], atol=1e-6)
    assert_allclose(result.history[0].hessian, [[2.0, 3.0], [3.0, 8.0]], rtol=1e-8)
    assert result.counts.hessian is not None and result.counts.gradient is not None
    assert result.counts.gradient == gradient_calls
    assert gradient_calls >= result.counts.hessian * 2 * 2
    assert result.counts.objective == exact.counts.objective


def test_trust_region_retain_derivatives_drops_only_the_record_matrices() -> None:
    """The trust-region retention switch changes the records, not the run.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The Rosenbrock function in three variables needs rejected and accepted trials. Retention
    decides only what the records copy, so the designs, values, counts, and statuses agree.
    Without retention, each record holds empty gradient, step, and Hessian arrays.

    Regression: Prevent the retention switch from changing the trust-region arithmetic or from
    copying the Hessian into every trial record.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: np.sum(
            100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2, axis=1
        ),
        initial_design=np.full(3, -0.5),
        lower=np.full(3, -2.0),
        upper=np.full(3, 2.0),
    )
    full = trust_region(problem)
    lean = trust_region(problem, options=TrustRegionOptions(retain_derivatives=False))
    assert full.status is lean.status
    assert np.array_equal(full.point, lean.point)
    assert full.counts == lean.counts
    assert [record.trial_objective_value for record in full.history] == [
        record.trial_objective_value for record in lean.history
    ]
    for record in lean.history:
        assert record.hessian.shape == (0, 0)
        assert record.gradient.size == record.search_direction.size == 0


def _shifted_quadratic() -> OptimizationProblem:
    """Return the quadratic ``(x0 - 1)**2 + 10 (x1 + 2)**2`` on ``[-5, 5]**2`` from the origin.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Bound-only problem with the interior minimizer ``(1, -2)``.
    """
    return OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2 + 10.0 * (x[:, 1] + 2.0) ** 2,
        initial_design=[0.0, 0.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


def test_lbfgs_reports_the_projected_gradient_norm_of_the_accepted_design() -> None:
    """Limited-memory BFGS reports the norm that it computed at its accepted design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The method evaluates the gradient right after each accepted step, so a run that ends with
    MAX_ITERATIONS after one moving step still knows the stationarity measure of its design.
    The first step from the origin does not reach the minimizer, so the norm is positive.

    Regression: L-BFGS drops its known norm.
    """
    result = limited_memory_bfgs(
        _shifted_quadratic(), options=LimitedMemoryBFGSOptions(max_iterations=1)
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.projected_gradient_norm is not None
    assert result.projected_gradient_norm > 0.0


def test_trust_region_reports_the_radius_of_the_next_trial() -> None:
    """The trust-region result keeps the next radius independent of history and stop requests.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    ``final_radius`` is ``next_trust_radius`` of the last completed trial. Without a trial
    (``max_iterations=0``) it is ``initial_radius``. A one-record history gives the same value,
    and a stop request after the first trial reports that trial's updated radius, not the radius
    that generated it. The stopped trial was accepted, so its design has no new gradient and the
    final projected-gradient norm is unavailable.

    Regression: the radius exists only in retained records.
    """
    problem = _shifted_quadratic()
    full = trust_region(problem)
    assert full.final_radius == full.history[-1].next_trust_radius
    assert full.projected_gradient_norm is not None
    initial = trust_region(problem, options=TrustRegionOptions(max_iterations=0))
    assert initial.final_radius == TrustRegionOptions().initial_radius
    short = trust_region(problem, options=TrustRegionOptions(history_limit=1))
    assert short.final_radius == full.final_radius
    stopped = trust_region(problem, options=TrustRegionOptions(stop_callback=lambda _: True))
    assert stopped.status is OptimizationStatus.STOPPED
    assert stopped.final_radius == stopped.history[-1].next_trust_radius
    assert stopped.final_radius != stopped.history[-1].trust_radius
    assert stopped.history[-1].step_accepted
    assert stopped.projected_gradient_norm is None
