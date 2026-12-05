# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check trust-region and limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) optimization."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import ModifiedNewtonOptions
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designoptpy.point.methods.modified_newton import modified_newton
from designoptpy.point.methods.trust_region import TrustRegionOptions, trust_region
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import GradientOptimizationResult, OptimizationStatus


def _anisotropic_bowl() -> OptimizationProblem:
    """Return ``(x0**2 + 4 x1**2) / 2`` on ``[-5, 5]**2`` from (2, 1), with minimizer (0, 0)."""
    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] ** 2 + 4 * points[:, 1] ** 2) / 2,
        initial_design=[2.0, 1.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


def test_trust_region_exact_quadratic_step_and_model_agreement() -> None:
    """A Newton step solves a quadratic exactly, and the model predicts the actual decrease."""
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
    """Negative curvature sends the step to the trust boundary, not to an uphill Newton point."""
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
    """A trial with a poor reduction ratio is rejected and does not report convergence."""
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
    """A rejected trial keeps the design, so the next trial reuses its Hessian."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 4 / 4 - points[:, 0] ** 2 / 2,
        initial_design=[0.1],
        lower=[-5.0],
        upper=[5.0],
    )
    hessian_points: list[FloatArray] = []

    def hessian(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Return the exact quartic Hessian ``3 x**2 - 1`` and record where it was requested."""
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
    # From x = 0.1 the radius-3 trial predicts a decrease, but the quartic increases.
    assert not accepted[0]
    assert_allclose(result.history[1].starting_point, result.history[0].starting_point)
    assert_allclose(result.history[1].hessian, result.history[0].hessian)
    # The Hessian is computed at the start and after each accepted step that another trial
    # follows.
    assert len(hessian_points) == result.counts.hessian == 1 + sum(accepted[:-1])
    assert len(hessian_points) < result.n_iterations


def test_trust_region_cauchy_safeguard_recovers_from_bound_truncation() -> None:
    """A Newton step blocked at a bound falls back to a feasible Cauchy descent step."""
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
    """Default finite differences solve a smooth bowl with monotone accepted values."""
    result = solver(_anisotropic_bowl())
    assert result.success
    assert_allclose(result.point, [0.0, 0.0], atol=2e-5)
    assert np.all(np.diff(result.objective_history) <= 1e-12)


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_local_methods_handle_active_and_fixed_coordinates(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """Bound-aware derivatives stay inside a box with a fixed axis and count every probe."""
    sampled = []

    def objective(points: FloatArray) -> FloatArray:
        """Record each row and evaluate a bowl whose free minimizer (3, 1, 0) is outside the box."""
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
    # Clipping the free minimizer (3, 1, 0) to the box gives (1, 1, 2).
    assert_allclose(result.point, [1.0, 1.0, 2.0], atol=2e-5)
    assert np.all(np.asarray(sampled) >= problem.bounds.lower)
    assert np.all(np.asarray(sampled) <= problem.bounds.upper)
    assert result.counts.objective == len(sampled)


def test_lbfgs_two_loop_step_matches_hand_computed_one_dimensional_secant() -> None:
    """The first secant pair gives inverse curvature 1/3, and the next step reaches zero."""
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
    # From 2 to -1 on 1.5 x**2, s = -3 and y = -9, so s * y = 27 and s * y / (y * y) = 1/3.
    assert first.curvature == pytest.approx(27.0)
    assert first.update_applied
    assert second.initial_inverse_scale == pytest.approx(1 / 3)
    assert_allclose(second.search_direction, [1.0], atol=1e-12)
    assert result.success
    assert_allclose(result.point, [0.0], atol=1e-12)


def test_lbfgs_negative_curvature_pair_is_skipped() -> None:
    """A concave step is accepted, but its negative-curvature pair stays out of memory."""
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
    """Stored secant pairs respect the memory cap, and retained arrays are read-only."""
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
    """A failed Armijo search keeps the start and does not report convergence."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: 50 * points[:, 0] ** 2,
        initial_design=[1.0],
        lower=[-1000.0],
        upper=[1000.0],
    )
    # On 50 x**2 from 1, the single unit trial along -100 is too long.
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
    """A zero iteration budget returns the evaluated start without derivative work."""
    result = solver(_anisotropic_bowl(), options=options_type(max_iterations=0))
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    # The bowl value at the start (2, 1) is 4.
    assert result.objective_value == pytest.approx(4.0)
    assert result.n_iterations == 0
    assert result.counts.gradient == 0


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_stationary_but_infeasible_point_is_not_success(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """A stationary objective with a violated constraint is not reported as success."""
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
    """Final feasibility uses the problem constraint tolerance, not a looser default."""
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
    """Invalid radii, memory sizes, and search fractions raise when the options are built."""
    with pytest.raises(ValueError, match=keyword):
        options_type(**{keyword: value})


def test_trust_region_rejects_nonsymmetric_hessian() -> None:
    """The trust region rejects a nonsymmetric Hessian callback before it uses the model."""
    with pytest.raises(ValueError, match="hessian_function"):
        trust_region(
            _anisotropic_bowl(),
            hessian_function=lambda scalar, point: np.array([[1.0, 2.0], [0.0, 1.0]]),
        )


def test_trust_region_radius_exhaustion_keeps_last_accepted_point() -> None:
    """Radius exhaustion is a failed step that keeps the last accepted point and read-only data."""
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
    """Result counters match the observed callback work, including the final gradient."""
    objective_batches: list[int] = []
    constraint_batches: list[int] = []
    gradients: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and batches of ``(x - 1)**2``."""
        objective_batches.append(len(points))
        return (points[:, 0] - 1) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count calls of the inequality ``-x <= 0``, which holds at the optimum."""
        constraint_batches.append(len(points))
        return -points[:, 0]

    def equality(points: FloatArray) -> FloatArray:
        """Count calls of the separate equality ``x - 1 = 0``, which holds at the optimum."""
        constraint_batches.append(len(points))
        return points[:, 0] - 1

    def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Record each query and return the exact gradient ``2 (x - 1)``."""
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
    # The final gradient describes the returned design.
    assert_allclose(gradients[-1], result.point, atol=1e-12)


@pytest.mark.parametrize("solver", [trust_region, limited_memory_bfgs])
def test_near_active_bound_does_not_block_other_coordinates(
    solver: Callable[..., GradientOptimizationResult],
) -> None:
    """A bound one unit in the last place (ULP) away does not block descent in other coordinates."""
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
    """L-BFGS reaches the free optimum of a convex quadratic with two active bounds."""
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
    """A rejected memory-based search clears the pairs and retries along the negative gradient."""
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
    # sqrt(1 + x**2) flattens away from zero, so the pair gives the inverse curvature s / y of
    # about 19, and that direction reaches the bound -5 where the value rises.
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
    """A box narrower than the tolerance certifies only its minimizer, not a unit gradient."""
    # The projected gradient is one until x reaches the upper bound. The mapping
    # x - clip(x - g) is only 7.5e-9 at the start and would pass the tolerance 1e-6.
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
    """Both methods solve a bowl with outward infinite bounds."""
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
    """L-BFGS retention switches drop record arrays without changing the run."""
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
    """A gradient-difference Hessian uses only gradient calls and needs a gradient callback."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2 + 3.0 * x[:, 0] * x[:, 1] + 4.0 * x[:, 1] ** 2,
        initial_design=[1.0, -2.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )
    calls = 0

    def gradient(_scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Count one call and return the exact gradient ``(2 x0 + 3 x1, 3 x0 + 8 x1)``."""
        nonlocal calls
        calls += 1
        return np.array([2.0 * x[0] + 3.0 * x[1], 3.0 * x[0] + 8.0 * x[1]])

    def exact_hessian(_scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        """Return the constant Hessian ``[[2, 3], [3, 8]]``."""
        return np.array([[2.0, 3.0], [3.0, 8.0]])

    if method == "modified_newton":
        result = modified_newton(
            problem,
            options=ModifiedNewtonOptions(hessian_from_gradient=True),
            gradient_function=gradient,
        )
        gradient_calls = calls
        exact = modified_newton(problem, gradient_function=gradient, hessian_function=exact_hessian)
        with pytest.raises(ValueError, match="hessian_from_gradient requires"):
            modified_newton(problem, options=ModifiedNewtonOptions(hessian_from_gradient=True))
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
    # Each Hessian costs two gradient calls per variable.
    assert gradient_calls >= result.counts.hessian * 2 * 2
    # The objective rows equal those of an exact-Hessian run: the start and the trials only.
    assert result.counts.objective == exact.counts.objective


def test_trust_region_retain_derivatives_drops_only_the_record_matrices() -> None:
    """The trust-region retention switch drops record matrices without changing the run."""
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
    """Return ``(x0 - 1)**2 + 10 (x1 + 2)**2`` on ``[-5, 5]**2`` from the origin."""
    return OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2 + 10.0 * (x[:, 1] + 2.0) ** 2,
        initial_design=[0.0, 0.0],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )


def test_lbfgs_reports_the_projected_gradient_norm_of_the_accepted_design() -> None:
    """L-BFGS reports the projected-gradient norm of its accepted design after a step limit."""
    result = limited_memory_bfgs(
        _shifted_quadratic(), options=LimitedMemoryBFGSOptions(max_iterations=1)
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.projected_gradient_norm is not None
    # One step from the origin does not reach the minimizer, so the norm is positive.
    assert result.projected_gradient_norm > 0.0


def test_trust_region_reports_the_radius_of_the_next_trial() -> None:
    """The trust-region result reports the radius of the next trial without retained history."""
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
    # The stopped trial was accepted, so its new design has no gradient yet.
    assert stopped.projected_gradient_norm is None
