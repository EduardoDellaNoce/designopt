"""Check bounded optimization results against analytic solutions and numerical invariants.

Controlled problems exercise active bounds, integer projection, derivative domains, and
independent coefficient storage.
Linear and quadratic programs include degenerate constraints and directions with zero curvature.
Retention checks compare result values and callback observations independently of stored history
size.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from designopt.core.arrays import FloatArray
from designopt.point.adapters import scipy_minimize
from designopt.point.differentiation import (
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
)
from designopt.point.line_search import BacktrackingOptions, backtracking_search
from designopt.point.methods.active_set import solve_quadratic_program
from designopt.point.methods.bayesian_optimization import GaussianProcess
from designopt.point.methods.conjugate_gradient import conjugate_gradient
from designopt.point.methods.linear_program import solve_linear_program
from designopt.point.methods.modified_newton import modified_newton
from designopt.point.methods.pareto_search import (
    ParetoSearchOptions,
    nondominated_mask,
    pareto_search,
)
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.simplex import simplex
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.problem import Bounds, LinearConstraints, OptimizationProblem
from designopt.point.program_models import LinearProgram, QuadraticProgram
from designopt.point.results import OptimizationResult, OptimizationStatus


def test_near_equal_pareto_vectors_have_an_acyclic_front() -> None:
    """Near-equal tradeoffs retain a nonempty aligned Pareto archive.

    Tolerance comparisons must not create a dominance cycle that removes every candidate.
    """
    values = 1e-6 * np.array([[0, 0, 0], [-2, 1, 1], [-1, -1, 2]])
    np.testing.assert_array_equal(nondominated_mask(values, tolerance=1e-6), [True, True, True])
    problem = OptimizationProblem(lambda points: points, values, Bounds([-1e-5] * 3, [1e-5] * 3))
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=3, max_iterations=1, generator=np.random.default_rng(42)
        ),
    )
    assert result.pareto_designs.shape[0] > 0
    assert np.all(np.isfinite(result.pareto_designs))
    assert np.all(problem.bounds.contains(result.pareto_designs))
    np.testing.assert_allclose(result.pareto_objectives, result.pareto_designs, atol=1e-12)
    np.testing.assert_array_equal(nondominated_mask([[0.0, 0.0], [1.0, 1.0]]), [True, False])


@pytest.mark.parametrize(
    "cost,lower,upper,expected",
    [
        ([1.0], [0.0], [1.0], [0.0]),
        ([1.0], [2.0], [4.0], [2.0]),
        ([1.0, -1.0], [0.0, 0.0], [1.0, 2.0], [0.0, 2.0]),
    ],
)
def test_simplex_recovers_the_optimal_basic_design(
    cost: list[float], lower: list[float], upper: list[float], expected: list[float]
) -> None:
    """Positive nonbasic costs cannot be confused with basic slack columns."""
    result = simplex(cost, 0.0, None, None, None, None, lower, upper)
    assert result.success
    np.testing.assert_allclose(result.point, expected, atol=1e-9)
    assert result.objective_value == pytest.approx(np.dot(cost, expected), abs=1e-9)


def test_semidefinite_qp_follows_a_null_space_descent_direction() -> None:
    """A linear convex quadratic model reaches the bounding optimum.

    Zero curvature permits linear descent until a real bound becomes active.
    """
    result = solve_quadratic_program(
        QuadraticProgram(np.zeros((1, 1)), np.array([-1.0]), 0.0, Bounds([0.0], [1.0])), [0.5]
    )
    assert result.success
    np.testing.assert_allclose(result.point, [1.0], atol=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)


def test_integer_projection_respects_fractional_endpoints() -> None:
    """Projection selects feasible integers while preserving real coordinates."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.2, -1.8, 0.5]],
        Bounds([0.2, -1.8, 0.0], [1.8, -0.2, 1.0]),
        integer_variables=np.array([0, 1]),
    )
    np.testing.assert_allclose(
        problem.project([[0.2, -0.2, 0.3], [1.8, -1.8, 0.7]]),
        [[1.0, -1.0, 0.3], [1.0, -1.0, 0.7]],
        atol=1e-12,
    )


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


@pytest.mark.parametrize(
    "derivative",
    [finite_difference_gradient, finite_difference_jacobian, finite_difference_hessian],
)
def test_derivative_rejects_invalid_steps(derivative: Callable[..., FloatArray]) -> None:
    """Every derivative boundary enforces the documented positive step."""
    with pytest.raises(ValueError, match="relative_step"):
        derivative(lambda x: np.sum(x * x), [0.0], relative_step=0.0)


def test_bounded_hessian_skips_fixed_coordinates() -> None:
    """A fixed dimension is never perturbed by derivative evaluation."""

    def objective(point: FloatArray) -> float:
        """Return a quadratic only on its declared domain."""
        assert point[0] == pytest.approx(0.0, abs=1e-12)
        assert 0.0 <= point[1] <= 1.0
        return float(point[1] ** 2)

    hessian = finite_difference_hessian(
        objective, [0.0, 0.0], bounds=Bounds([0.0, 0.0], [0.0, 1.0])
    )
    np.testing.assert_allclose(hessian, [[0.0, 0.0], [0.0, 2.0]], atol=1e-5)


def test_free_unbounded_lp_retains_its_status() -> None:
    """Missing solver candidates use a finite diagnostic anchor."""
    result = solve_linear_program(LinearProgram(np.array([1.0]), 0.0, Bounds([-np.inf], [np.inf])))
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success
    assert np.all(np.isfinite(result.point))


def test_constraint_composition_survives_dataclass_replacement() -> None:
    """Replacing unrelated problem fields preserves each residual without duplicate composition."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.2]],
        Bounds([0.0], [1.0]),
        linear_constraints=LinearConstraints(
            dimension=1, inequality_matrix=np.array([[1.0]]), inequality_rhs=np.array([0.5])
        ),
    )
    renamed = replace(replace(problem, name="first"), name="second")
    np.testing.assert_allclose(
        renamed.constraints.evaluate([[0.2]]).inequality, [[-0.3]], atol=1e-12
    )


def test_trust_constr_records_its_two_argument_callback() -> None:
    """The advertised solver accepts and records trust-constr iterations."""
    result = scipy_minimize(
        OptimizationProblem(lambda x: (x[:, 0] - 0.5) ** 2, [[0.2]], Bounds([0.0], [1.0])),
        method="trust-constr",
    )
    assert result.success
    assert result.objective_value < 1e-8
    assert result.history


def test_exhausted_backtracking_returns_the_evaluated_start() -> None:
    """A failed trial cannot return an unevaluated, worsening step."""
    result = backtracking_search(
        lambda x: float(x[0] ** 2),
        [1.0],
        [-1.0],
        10.0,
        gradient=np.array([2.0]),
        options=BacktrackingOptions(max_iterations=1),
    )
    assert not result.converged
    assert result.step_size == pytest.approx(0.0, abs=1e-12)


def test_gp_rejects_nonfinite_configuration_and_bad_queries() -> None:
    """Invalid public Gaussian process (GP) inputs fail before numerical factorization."""
    with pytest.raises(ValueError, match="length_scale"):
        GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), length_scale=np.nan)
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="points"):
        model.predict([[0.0, 1.0]])
    prediction = model.predict([[0.0], [1.0]])
    np.testing.assert_allclose(prediction.mean, [0.0, 1.0], atol=1e-6)


def test_sampling_initial_record_belongs_to_the_first_evaluated_row() -> None:
    """An explicit sampling sweep pairs its initial point with that row's value."""
    from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization

    problem = OptimizationProblem(lambda points: -points[:, 0], [[0.5]], Bounds([0.0], [1.0]))
    result = sampling_optimization(
        problem, options=SamplingOptions(points=np.array([[0.0], [0.8]]))
    )
    np.testing.assert_allclose(result.initial_point, [0.0], atol=1e-12)
    assert result.initial_objective_value == pytest.approx(0.0, abs=1e-12)


def test_rank_deficient_equalities_preserve_the_convex_optimum() -> None:
    """Redundant affine (linear terms plus a constant) equalities do not prevent a valid quadratic
    programming (QP) Karush-Kuhn-
        Tucker (KKT) solution.

        Dependent equality rows describe the same feasible set and must not alter the solution.
    """
    program = QuadraticProgram(
        np.eye(2),
        np.zeros(2),
        0.0,
        Bounds([-2.0, -2.0], [2.0, 2.0]),
        equality_matrix=np.array([[1.0, 1.0], [2.0, 2.0]]),
        equality_rhs=np.array([1.0, 2.0]),
    )
    result = solve_quadratic_program(program, [1.0, 0.0])
    assert result.success
    np.testing.assert_allclose(result.point, [0.5, 0.5], atol=1e-8)


def test_program_coefficients_are_independent_of_caller_mutation() -> None:
    """Coefficient models own read-only copies of every retained numerical array."""
    linear = np.array([1.0])
    matrix = np.array([[1.0]])
    program = LinearProgram(
        linear, 0.0, Bounds([0.0], [1.0]), inequality_matrix=matrix, inequality_rhs=np.array([0.5])
    )
    linear[0] = -1.0
    matrix[0, 0] = -1.0
    result = solve_linear_program(program)
    np.testing.assert_allclose(result.point, [0.0], atol=1e-9)
    with pytest.raises(ValueError):
        program.linear[0] = 3.0

    # Both retained constraint coefficients determine this optimum.
    matrix = np.array([[1.0]])
    rhs = np.array([0.5])
    constrained = LinearProgram(
        [-1.0], 0.0, Bounds([0.0], [1.0]), inequality_matrix=matrix, inequality_rhs=rhs
    )
    matrix[0, 0] = 2.0
    rhs[0] = 0.25
    result = solve_linear_program(constrained)
    assert result.success
    np.testing.assert_allclose(result.point, [0.5], atol=1e-9)
    np.testing.assert_allclose(constrained.inequality_matrix, [[1.0]], atol=1e-12)
    np.testing.assert_allclose(constrained.inequality_rhs, [0.5], atol=1e-12)
    with pytest.raises(ValueError):
        constrained.inequality_matrix[0, 0] = 3.0
    with pytest.raises(ValueError):
        constrained.inequality_rhs[0] = 3.0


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


def test_standard_quadratic_conversion_preserves_the_objective() -> None:
    """The half-quadratic convention converts to the Python model exactly once.

    The conversion accounts for the one-half multiplier in the source quadratic convention.
    """
    from designopt.point.coefficients import ProgramCoefficients

    coefficients = ProgramCoefficients(
        np.array([[2.0]]),
        np.array([-2.0]),
        1.0,
        np.empty((0, 1)),
        np.empty(0),
        np.empty((0, 1)),
        np.empty(0),
    )
    program = QuadraticProgram.from_coefficients(coefficients, Bounds([0.0], [2.0]))
    result = solve_quadratic_program(program, [0.2])
    np.testing.assert_allclose(result.point, [1.0], atol=1e-9)
    assert result.objective_value == pytest.approx(0.0, abs=1e-9)
