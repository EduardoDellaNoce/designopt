"""Check point solver results, budgets, and conditioning against controlled numerical cases.

Equivalent coordinate and constraint units must preserve analytic linear and quadratic optima.
Tiny curvature and subnormal coefficients must retain material effects across wide domains.
Other cases separate feasibility, mathematical convergence, budget completion, and retained
evidence.
Independent callback counters check work without relying on stored trace length.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import Generator

from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.coefficients import ProgramCoefficients
from designopt.point.differentiation import bfgs_hessian_update, bfgs_inverse_update
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.line_search import BacktrackingOptions, backtracking_search
from designopt.point.methods.active_set import (
    ActiveSetOptions,
    _quadratic_tangent_step,
    solve_quadratic_program,
)
from designopt.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designopt.point.methods.conjugate_gradient import conjugate_gradient
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designopt.point.methods.method_of_moving_asymptotes import (
    MmaOptions,
    method_of_moving_asymptotes,
)
from designopt.point.methods.modified_newton import ModifiedNewtonOptions, modified_newton
from designopt.point.methods.pareto_search import ParetoSearchOptions, pareto_search
from designopt.point.methods.particle_swarm import ParticleSwarmOptions, particle_swarm
from designopt.point.methods.pattern_search import (
    PatternSearchOptions,
    PatternSearchResult,
    pattern_search,
)
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designopt.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designopt.point.methods.simplex import SimplexOptions, simplex
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.options import FeasibleStartOptions, LocalOptions, PopulationOptions
from designopt.point.problem import (
    Bounds,
    FloatArray,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.program_models import QuadraticProgram, _symmetric_part
from designopt.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designopt.point.results import (
    IterationRecord,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
    SequentialOptimizationResult,
)
from designopt.point.workflow_dispatch import solve
from designopt.point.workflow_wrappers import nonlinear_constraint_violation


@pytest.mark.parametrize("coefficient,rhs", [(1e-12, 1.0), (1.0, 1e12)])
@pytest.mark.parametrize("cost", [-1.0, -2.0])
def test_scaled_simplex_certifies_the_analytic_bounded_optimum(
    coefficient: float, rhs: float, cost: float
) -> None:
    """Equivalent row scalings retain a real limiting constraint and dual optimum."""
    result = simplex([cost], 0.0, [[coefficient]], [rhs], None, None, [0.0], None)
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.success
    np.testing.assert_allclose(result.point, [1e12], rtol=1e-10, atol=1.0)
    assert result.objective_value == pytest.approx(cost * 1e12, rel=1e-10)


def test_simplex_shares_one_budget_between_feasibility_and_optimization() -> None:
    """A feasibility pivot cannot grant phase II a second independent budget."""
    result = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[1.0, 1.0]],
        [1.0],
        [0.0, 0.0],
        None,
        options=SimplexOptions(max_iterations=1),
    )
    assert result.n_iterations <= 1
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert np.sum(result.point) == pytest.approx(1.0, abs=1e-9)


def test_simplex_removes_dependent_equalities_without_losing_primal_feasibility() -> None:
    """Redundant artificial rows can be cleaned up and preserve a real optimum."""
    result = simplex(
        [-1.0, -1.0], 0.0, None, None, [[1.0, 1.0], [2.0, 2.0]], [1.0, 2.0], [0.0, 0.0], None
    )
    assert result.success
    assert np.all(result.point >= -1e-9)
    assert np.sum(result.point) == pytest.approx(1.0, abs=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)


@pytest.mark.parametrize(
    "solver,controls",
    [
        (steepest_descent, LocalOptions),
        (conjugate_gradient, LocalOptions),
        (quasi_newton, LocalOptions),
        (modified_newton, ModifiedNewtonOptions),
        (differential_evolution, DifferentialEvolutionOptions),
    ],
)
@pytest.mark.parametrize("tolerance,residual,expected", [(1e-10, 5e-7, False), (1e-3, 5e-5, True)])
@pytest.mark.parametrize("channel", ["inequality", "equality"])
def test_legacy_final_feasibility_uses_both_configured_channels(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
    tolerance: float,
    residual: float,
    expected: bool,
    channel: str,
) -> None:
    """Strict and relaxed residual tolerances determine final feasibility separately."""
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), residual if channel == "inequality" else -1.0),
        equality=lambda x: np.full(len(x), residual if channel == "equality" else 0.0),
        tolerance=tolerance,
    )
    problem = OptimizationProblem(
        lambda x: np.zeros(len(x)), [[0.5]], Bounds([0.0], [1.0]), constraints
    )
    result = solver(problem, options=controls(max_iterations=1))
    assert result.feasible is expected
    assert result.success is expected
    assert result.status is (
        OptimizationStatus.CONVERGED if expected else OptimizationStatus.INFEASIBLE
    )


@pytest.mark.parametrize(
    "solver,controls",
    [
        (steepest_descent, LocalOptions),
        (conjugate_gradient, LocalOptions),
        (quasi_newton, LocalOptions),
        (modified_newton, ModifiedNewtonOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (sampling_optimization, SamplingOptions),
    ],
)
def test_legacy_counts_match_rows_seen_by_separate_callbacks(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
) -> None:
    """Objective and independent constraint callback rows include final validation."""
    observed = {"objective": 0, "inequality": 0, "equality": 0}

    def objective(x: FloatArray) -> FloatArray:
        """Count controlled objective rows."""
        observed["objective"] += len(x)
        return x[:, 0] ** 2

    def inequality(x: FloatArray) -> FloatArray:
        """Count controlled inequality callback rows."""
        observed["inequality"] += len(x)
        return x[:, 0] - 1.0

    def equality(x: FloatArray) -> FloatArray:
        """Count controlled equality callback rows."""
        observed["equality"] += len(x)
        return np.zeros(len(x))

    problem = OptimizationProblem(
        objective,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=inequality, equality=equality),
    )
    options = (
        controls(max_evaluations=3, batch_size=2)
        if controls is SamplingOptions
        else controls(max_iterations=1)
    )
    result = solver(problem, options=options)
    assert result.counts.objective == observed["objective"]
    assert result.counts.constraints == observed["inequality"] + observed["equality"]
    assert result.counts.objective_batches is not None
    assert result.counts.constraint_batches is not None


@pytest.mark.parametrize(
    "solver,controls",
    [
        (genetic_algorithm, GeneticAlgorithmOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (particle_swarm, ParticleSwarmOptions),
    ],
)
@pytest.mark.parametrize("seed_count", [0, 1, 4])
def test_population_sampler_fills_only_missing_rows_and_preserves_seeds(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
    seed_count: int,
) -> None:
    """Custom generated rows supplement empty, partial, and complete starts."""
    initial = np.array([[0.0], [0.25], [0.5], [0.75]])[:seed_count].copy()
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, initial, Bounds([0.0], [4.0]))
    requested = []

    def sampler(
        problem: OptimizationProblem,
        count: int,
        generator: Generator,
        options: Mapping[str, object],
    ) -> FloatArray:
        """Supply the requested missing population at an inferior feasible point."""
        requested.append(count)
        return np.full((count, 1), 3.0)

    result = solver(
        problem, options=controls(max_iterations=0, population_size=4), sampling_function=sampler
    )
    assert requested == ([] if seed_count == 4 else [4 - seed_count])
    assert result.objective_value == pytest.approx(0.0 if seed_count else 9.0, abs=1e-9)
    assert np.all(problem.bounds.contains(result.initial_population))
    np.testing.assert_allclose(
        np.sort(result.initial_population[:, 0]),
        np.sort(np.concatenate((initial[:, 0], np.full(4 - seed_count, 3.0)))),
        atol=1e-12,
        rtol=0.0,
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.converged


def test_mma_fixed_coordinate_matches_the_free_problem_without_invalid_arithmetic() -> None:
    """An irrelevant fixed coordinate does not alter reciprocal optimization."""
    constraints = NonlinearConstraints(inequality=lambda x: np.full(len(x), -1.0))
    free = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2, [[0.8]], Bounds([0.0], [1.0]), constraints
    )
    fixed = OptimizationProblem(
        lambda x: (x[:, 1] - 0.3) ** 2, [[7.0, 0.8]], Bounds([7.0, 0.0], [7.0, 1.0]), constraints
    )
    with np.errstate(divide="raise", invalid="raise"):
        a = method_of_moving_asymptotes(free, options=MmaOptions(max_iterations=3))
        b = method_of_moving_asymptotes(fixed, options=MmaOptions(max_iterations=3))
    assert b.point[0] == pytest.approx(7.0, abs=1e-9)
    assert b.objective_value == pytest.approx(a.objective_value, abs=1e-6)
    assert b.objective_value < 0.25
    assert b.status is a.status


def test_default_sqp_safeguards_indefinite_hessian_and_reaches_a_bounded_optimum() -> None:
    """Negative objective curvature produces a real step and a valid first-order optimum."""
    problem = OptimizationProblem(
        lambda x: -(x[:, 0] ** 2),
        [[0.5]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), -1.0)),
    )
    result = sequential_quadratic_programming(problem, options=SqpOptions(max_iterations=5))
    assert result.success
    assert result.feasible
    assert result.objective_value == pytest.approx(-1.0, abs=1e-6)
    assert abs(result.point[0]) == pytest.approx(1.0, abs=1e-6)


def test_scipy_preflight_rejects_bounds_ignoring_method_before_callback() -> None:
    """A bound-incompatible solver cannot evaluate or certify an outside optimum."""
    calls = []
    problem = OptimizationProblem(
        lambda x: calls.append(x.copy()) or (x[:, 0] - 3.0) ** 2, [[0.5]], Bounds([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="bounds"):
        scipy_minimize(problem, method="BFGS")
    assert not calls


@pytest.mark.parametrize("maxiter", [0, 1])
def test_scipy_de_projects_integer_start_before_all_callbacks(maxiter: int) -> None:
    """Differential evolution callbacks and results use integer-feasible designs."""
    seen = []

    def objective(x: FloatArray) -> FloatArray:
        """Reject fractional integer designs at every callback boundary."""
        np.testing.assert_allclose(x[:, 0], np.rint(x[:, 0]), rtol=0.0, atol=1e-12)
        seen.extend(x[:, 0])
        return (x[:, 0] - 1.0) ** 2

    problem = OptimizationProblem(
        objective, [[0.2]], Bounds([0.2], [1.8]), integer_variables=np.array([0])
    )
    result = scipy_differential_evolution(
        problem, seed=1, options={"maxiter": maxiter, "polish": False, "popsize": 5}
    )
    assert result.initial_point[0] == pytest.approx(1.0, abs=1e-9)
    assert result.initial_objective_value == pytest.approx(0.0, abs=1e-9)
    assert result.n_iterations <= maxiter
    assert result.counts.objective == len(seen)


def test_scipy_de_polish_is_explicit_and_generation_budget_remains_honest() -> None:
    """Polishing can improve the initial candidate while the completed generation count remains
    zero.
    """
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.371) ** 2, [[0.8]], Bounds([0.0], [1.0]))
    plain = scipy_differential_evolution(
        problem, seed=4, options={"maxiter": 0, "polish": False, "popsize": 5}
    )
    polished = scipy_differential_evolution(
        problem, seed=4, options={"maxiter": 0, "polish": True, "popsize": 5}
    )
    assert plain.n_iterations == polished.n_iterations == 0
    assert polished.objective_value <= plain.objective_value + 1e-9
    assert polished.objective_value == pytest.approx(0.0, abs=1e-8)
    assert polished.counts.objective >= plain.counts.objective
    assert polished.budget_exhausted
    assert not polished.converged


def test_repaired_sequential_initial_point_and_value_form_one_coherent_record() -> None:
    """The public initial pair describes the recovered search start."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(equality=lambda x: x[:, 0] - 1.0),
    )
    result = solve(
        problem,
        "pattern-search",
        refinement="scipy-minimize",
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.initial_objective_value == pytest.approx(
        float(result.initial_point[0] ** 2), abs=1e-6
    )
    np.testing.assert_allclose(result.initial_point, result.search_result.initial_point, atol=1e-6)


def test_logged_problem_keeps_one_residual_per_linear_constraint() -> None:
    """The logged copy keeps x <= 1.5 once, so the bounded minimum of (x - 2)**2 is x = 1.5."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 2.0) ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        linear_constraints=LinearConstraints(1, [[1.0]], [1.5]),
    )
    result = solve(
        problem,
        "pattern-search",
        log_evaluations=True,
        options=PatternSearchOptions(max_iterations=40, initial_mesh_size=0.25),
    )
    assert isinstance(result, PatternSearchResult)
    assert result.objective_log is not None
    np.testing.assert_allclose(result.point, [1.5], atol=1e-9)
    assert result.final_constraints.inequality.shape == (1, 1)
    np.testing.assert_allclose(result.final_constraints.inequality, [[0.0]], atol=1e-9)


@pytest.mark.parametrize("name", ["inequality_penalty", "equality_penalty", "inequality_barrier"])
def test_custom_merit_rejects_nan_and_bad_shapes(name: str) -> None:
    """Invalid custom policies fail before poisoning scalar merits or histories."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.0]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(
            inequality=lambda x: -np.ones(len(x)), equality=lambda x: np.zeros(len(x))
        ),
    )
    for policy in (
        lambda residuals: np.full_like(residuals, np.nan),
        lambda residuals: np.zeros((1, 2)),
    ):
        evaluator = ObjectiveEvaluator(problem, EvaluationOptions(**{name: policy}))
        with pytest.raises(ValueError, match=name):
            evaluator.scalar([0.0])


def test_armijo_boundary_accepts_equality_and_failed_search_retains_last_trial() -> None:
    """Exact threshold equality is accepted while rejection returns zero accepted step."""
    accepted = backtracking_search(
        lambda x: -0.3 * x[0], [0.0], [1.0], 1.0, gradient=np.array([-1.0])
    )
    assert accepted.converged
    assert accepted.step_size == pytest.approx(1.0, abs=1e-9)
    failed = backtracking_search(
        lambda x: x[0] ** 2,
        [0.0],
        [1.0],
        1.0,
        gradient=np.array([-1.0]),
        options=BacktrackingOptions(max_iterations=2, step_contraction_factor=0.5),
    )
    assert not failed.converged
    assert failed.step_size == pytest.approx(0.0, abs=1e-9)
    assert failed.last_rejected_trial is not None
    assert failed.last_rejected_trial.step_size == pytest.approx(0.5, abs=1e-9)
    assert failed.last_rejected_trial.objective == pytest.approx(0.25, abs=1e-9)


def test_sampling_outside_points_require_explicit_sweep_and_batch_size_is_effective() -> None:
    """Default containment rejects outside queries and sweep batches control actual work."""
    batches = []
    problem = OptimizationProblem(
        lambda x: batches.append(len(x)) or x[:, 0] ** 2, [[0.0]], Bounds([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="points"):
        sampling_optimization(problem, options=SamplingOptions(points=np.array([[2.0]])))
    result = sampling_optimization(
        problem,
        options=SamplingOptions(
            points=np.array([[0.0], [0.5], [1.0], [2.0]]), outside_points="sweep", batch_size=2
        ),
    )
    assert batches == [2, 2]
    assert result.counts.objective == 4
    np.testing.assert_allclose(result.evaluated_objectives, [0.0, 0.25, 1.0, 4.0], atol=1e-9)


def test_default_equality_violation_weight_and_explicit_weight_follow_normalized_residuals() -> (
    None
):
    """One normalized equality output group has the same default weight as an inequality."""
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), 2.0), equality=lambda x: np.full(len(x), 3.0)
    )
    assert nonlinear_constraint_violation([[0.0]], constraints)[0] == pytest.approx(11.0, abs=1e-9)
    assert nonlinear_constraint_violation([[0.0]], constraints, equality_penalty_factor=2.0)[
        0
    ] == pytest.approx(20.0, abs=1e-9)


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
    assert compact.merit_function is not None
    assert compact.merit_function(compact.point)[0] == pytest.approx(
        compact.objective_value, abs=1e-9
    )


@pytest.mark.parametrize("repeat,expected_rows", [(False, 1), (True, 3)])
def test_bayesian_known_designs_are_not_repeated_unless_noisy_mode_is_explicit(
    repeat: bool, expected_rows: int
) -> None:
    """Repeated acquisition optima do not spend extra default training work."""
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([0.0], [1.0]))
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=1,
            trial_batch_size=2,
            max_iterations=2,
            allow_repeated_evaluations=repeat,
        ),
        acquisition_optimizer=lambda objective, start, bounds, constraints: np.array([0.5]),
    )
    assert result.counts.objective == expected_rows
    assert len(result.evaluated_points) == expected_rows
    if repeat:
        assert all(np.all(record.predicted_improvement >= 0.0) for record in result.history)
    else:
        assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
        assert not result.converged


@pytest.mark.parametrize("update", [bfgs_hessian_update, bfgs_inverse_update])
def test_bfgs_relative_curvature_accepts_small_positive_changes(
    update: Callable[..., tuple[FloatArray, bool]],
) -> None:
    """Accept positive relative curvature when objective units make its absolute magnitude small."""
    matrix, applied = update(np.eye(1), [1e-4], [2e-12])
    assert applied
    assert np.all(np.isfinite(matrix))
    assert matrix[0, 0] > 0.0
    expected = 2e-8 if update is bfgs_hessian_update else 5e7
    np.testing.assert_allclose(matrix, [[expected]], rtol=1e-8, atol=0.0)


def test_callable_programs_support_absent_constraints_and_reject_nonmatching_models() -> None:
    """Bound-only affine (linear terms plus a constant)/quadratic programs solve while a cubic
    affine claim fails.
    """
    linear = optimization_linear_programming(lambda x: x[:, 0], [0.5], [0.0], [1.0])
    quadratic = optimization_quadratic_programming(
        lambda x: (x[:, 0] - 0.25) ** 2, [0.5], [0.0], [1.0]
    )
    assert linear.success and quadratic.success
    np.testing.assert_allclose(linear.point, [0.0], atol=1e-8)
    np.testing.assert_allclose(quadratic.point, [0.25], atol=1e-8)
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: -(x[:, 0] ** 3), [0.5], [0.0], [2.0])


def test_simplex_artificial_cleanup_consumes_the_remaining_pivot_budget() -> None:
    """A zero artificial basic variable still needs a budgeted cleanup pivot."""
    limited = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[-1.0, 0.0]],
        [0.0],
        [0.0, 0.0],
        [np.inf, 1.0],
        options=SimplexOptions(max_iterations=1),
    )
    solved = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[-1.0, 0.0]],
        [0.0],
        [0.0, 0.0],
        [np.inf, 1.0],
        options=SimplexOptions(max_iterations=2),
    )
    assert limited.n_iterations <= 1
    assert limited.status is OptimizationStatus.MAX_ITERATIONS
    assert not limited.success
    assert solved.success
    np.testing.assert_allclose(solved.point, [0.0, 1.0], atol=1e-9)


def test_default_mma_handles_multiple_inequalities_and_equalities() -> None:
    """The real reciprocal solver reaches an analytic feasible constrained minimum."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 0.3) ** 2 + (x[:, 1] - 0.7) ** 2,
        [[0.5, 0.5]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(
            inequality=lambda x: np.column_stack((x[:, 0] - 0.8, x[:, 1] - 0.9)),
            equality=lambda x: np.sum(x, axis=1) - 0.8,
        ),
    )
    result = method_of_moving_asymptotes(problem, options=MmaOptions(max_iterations=100))
    assert result.feasible
    assert result.objective_value == pytest.approx(0.02, abs=1e-5)
    np.testing.assert_allclose(result.point, [0.2, 0.6], atol=3e-3)
    assert np.sum(result.point) == pytest.approx(0.8, abs=1e-6)


def test_sqp_backtracking_restores_a_linear_equality_with_default_subsolver() -> None:
    """Strict merit weights give an infeasible linear start a useful restoring step."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(equality=lambda x: x[:, 0] - 1.0),
    )
    result = sequential_quadratic_programming(
        problem, options=SqpOptions(max_iterations=5), line_search_function=backtracking_search
    )
    assert result.feasible
    assert result.success
    np.testing.assert_allclose(result.point, [1.0], atol=1e-6)


def test_bayesian_budget_completion_is_feasible_with_or_without_harmless_constraints() -> None:
    """A feasible zero-generation result can be useful while its iteration budget prevents
    convergence.
    """
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.0]], Bounds([-1.0], [1.0]))
    free = bayesian_optimization(
        problem, options=BayesianOptions(initial_evaluations=1, max_iterations=0)
    )
    constrained = bayesian_optimization(
        replace(problem, constraints=NonlinearConstraints(inequality=lambda x: -np.ones(len(x)))),
        options=BayesianOptions(initial_evaluations=1, max_iterations=0),
    )
    assert not free.success and not constrained.success
    assert free.useful_completion and constrained.useful_completion
    assert free.feasible and constrained.feasible
    assert not free.converged and not constrained.converged
    assert free.budget_exhausted and constrained.budget_exhausted


def test_native_constrained_zero_iterations_preserve_an_honest_budget_result() -> None:
    """A zero outer budget evaluates the initial design without claiming first-order optimality.

    Evaluating a design alone cannot establish optimality without a stationarity check.
    """
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, 0] - 1.0),
    )
    for solver, controls in (
        (sequential_quadratic_programming, SqpOptions),
        (method_of_moving_asymptotes, MmaOptions),
    ):
        result = solver(problem, options=controls(max_iterations=0))
        assert result.n_iterations == 0
        assert result.budget_exhausted
        assert result.feasible
        assert not result.success
        assert not result.converged
        np.testing.assert_allclose(result.point, [0.5], atol=1e-9)


def test_scipy_analytic_derivatives_and_native_diagnostics_survive_normalization() -> None:
    """Analytic derivative functions supplied to the adapter solve a known minimum and retain Python
    evidence.
    """
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.4) ** 2, [[0.8]], Bounds([0.0], [1.0]))

    def gradient(point: FloatArray) -> FloatArray:
        """Differentiate the analytic objective on its supported bounded domain."""
        assert np.all(point >= 0.0) and np.all(point <= 1.0)
        return 2.0 * (point - 0.4)

    kept = scipy_minimize(problem, gradient=gradient)
    compact = scipy_minimize(problem, gradient=gradient, retain_backend_result=False)
    assert kept.success and compact.success
    np.testing.assert_allclose(kept.point, [0.4], atol=1e-8)
    np.testing.assert_allclose(compact.point, kept.point, atol=1e-8)
    assert kept.backend_result is not None
    assert compact.backend_result is None


def test_mma_all_fixed_coordinates_have_a_finite_stationary_result() -> None:
    """A fully fixed model is a legitimate bounded optimization problem."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 2.0) ** 2,
        [[7.0]],
        Bounds([7.0], [7.0]),
        NonlinearConstraints(inequality=lambda x: -np.ones(len(x))),
    )
    with np.errstate(divide="raise", invalid="raise"):
        result = method_of_moving_asymptotes(problem, options=MmaOptions(max_iterations=2))
    assert result.feasible and result.converged
    np.testing.assert_allclose(result.point, [7.0], atol=1e-9)
    assert result.objective_value == pytest.approx(25.0, abs=1e-9)


def test_numeric_affine_validation_rejects_a_deliberate_nonpolynomial_callback() -> None:
    """Finite independent probes detect a common sine mismatch without claiming proof."""
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: np.sin(x[:, 0]), [0.5], [0.0], [2.0])


def test_refinement_caps_combined_logs_without_losing_evaluated_rows() -> None:
    """A final call-record cap includes both phases while work counts remain complete."""
    objective_rows = 0
    constraint_rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count real model rows and return an analytic bounded quadratic."""
        nonlocal objective_rows
        objective_rows += len(points)
        return (points[:, 0] - 0.4) ** 2

    def constraint(points: FloatArray) -> FloatArray:
        """Count independently called nonlinear rows on a harmless inequality."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    problem = OptimizationProblem(
        objective, [[0.8]], Bounds([0.0], [1.0]), NonlinearConstraints(inequality=constraint)
    )
    result = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=2),
        refinement="scipy-minimize",
        log_evaluations=True,
        log_history_limit=1,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.success
    np.testing.assert_allclose(result.point, [0.4], atol=1e-5)
    assert result.objective_log is not None and result.constraint_log is not None
    assert len(result.objective_log.inputs) <= 1
    assert len(result.constraint_log.inputs) <= 1
    assert result.objective_log.truncated and result.constraint_log.truncated
    assert result.objective_log.number_of_evaluations == objective_rows
    logged_rows = result.constraint_log.number_of_evaluations
    assert logged_rows is not None
    assert len(result.constraint_log.samples) < logged_rows <= constraint_rows
    assert result.counts.objective == objective_rows
    assert result.counts.constraints == constraint_rows


def test_pattern_and_sampling_history_caps_preserve_completed_iterations() -> None:
    """A one-record trace retains the endpoint without changing completed work."""
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.4) ** 2, [[0.8]], Bounds([0.0], [1.0]))
    pattern = pattern_search(
        problem, options=PatternSearchOptions(max_iterations=4, history_limit=1)
    )
    sampled = sampling_optimization(
        problem,
        options=SamplingOptions(
            points=np.array([[0.8], [0.6], [0.4], [0.2]]), batch_size=1, history_limit=1
        ),
    )
    for result in (pattern, sampled):
        assert result.n_iterations == 4
        assert len(result.history) <= 1
        assert result.history[-1].iteration == result.n_iterations
        np.testing.assert_allclose(result.history[-1].point, result.point, atol=1e-9)
    np.testing.assert_allclose(sampled.evaluated_points[:, 0], [0.8, 0.6, 0.4, 0.2], atol=1e-9)
    assert sampled.counts.objective == 4


def test_pareto_history_cap_preserves_a_useful_feasible_archive() -> None:
    """Archive usefulness and completed work are independent of retained generations."""
    front_tolerance = 1e-6
    problem = OptimizationProblem(
        lambda x: np.column_stack((x[:, 0] ** 2, (1.0 - x[:, 0]) ** 2)),
        # Adjacent values can have the same rounded second objective.
        # Their first objectives can differ. Archive rows remain valid when this improvement is
        # below tolerance.
        [[0.5], [0.1], [0.10000000000000002]],
        Bounds([0.0], [1.0]),
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=4,
            max_iterations=3,
            max_stall_iterations=20,
            history_limit=1,
            front_tolerance=front_tolerance,
            generator=np.random.default_rng(31),
        ),
    )
    assert result.success and result.feasible
    assert result.n_iterations == 3
    assert len(result.history) <= 1
    assert result.history[-1].iteration == result.n_iterations
    assert result.pareto_designs.shape[0] > 0
    assert np.all(result.pareto_designs >= 0.0) and np.all(result.pareto_designs <= 1.0)
    coordinates = result.pareto_designs[:, 0]
    assert result.pareto_objectives.shape == (coordinates.size, 2)
    # On [0, 1], sqrt(f1)=x and sqrt(f2)=1-x identify the analytic Pareto front.
    # Improving either objective worsens the other.
    # Subtraction, squaring, and square roots at unit scale incur a few rounding units.
    # Tolerance 1e-12 allows this rounding and remains much smaller than the search margin.
    np.testing.assert_allclose(
        np.sqrt(result.pareto_objectives),
        np.column_stack((coordinates, 1.0 - coordinates)),
        rtol=0.0,
        atol=1e-12,
    )
    ordered_objectives = result.pareto_objectives[np.argsort(coordinates)]
    changes = np.diff(ordered_objectives, axis=0)
    assert np.all(changes[:, 0] >= -front_tolerance)
    assert np.all(changes[:, 1] <= front_tolerance)
    assert np.any(np.isclose(coordinates, 0.5, rtol=0.0, atol=1e-12))
    np.testing.assert_allclose(
        result.history[-1].pareto_designs, result.pareto_designs, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.history[-1].pareto_objectives, result.pareto_objectives, atol=1e-9
    )


@pytest.mark.parametrize(
    ("linear", "expected_point"),
    [([-1.0, 1e12], [1.0, 0.0]), ([1e12, -1.0], [0.0, 1.0])],
)
def test_simplex_large_worsening_cost_does_not_hide_a_unit_improvement(
    linear: list[float], expected_point: list[float]
) -> None:
    """A large worsening cost cannot suppress a separate bounded improving direction."""
    result = simplex(linear, 0.0, None, None, None, None, [0.0, 0.0], [1.0, 1.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, expected_point, rtol=0.0, atol=1e-10)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)
    assert result.history[-1].objective_value == pytest.approx(-1.0, abs=1e-10)


@pytest.mark.parametrize("first_unit", [1e-12, 1.0, 1e12])
def test_simplex_wide_box_costs_account_for_full_coordinate_movement(first_unit: float) -> None:
    """A small slope over a wide variable range contributes one full objective unit."""
    result = simplex(
        [-1e-12 / first_unit, -1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0, 0.0],
        [1e12 * first_unit, 1.0],
    )
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [1e12 * first_unit, 1.0], rtol=1e-10, atol=0.0)
    assert result.objective_value == pytest.approx(-2.0, abs=1e-10)
    assert result.history[-1].objective_value == pytest.approx(-2.0, abs=1e-10)
    np.testing.assert_allclose(result.history[-1].point, result.point, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("coordinate_units", [(1.0, 1.0), (1e-12, 1e12), (1e12, 1e-12)])
def test_simplex_coupled_optimum_is_invariant_under_row_and_coordinate_units(
    row_unit: float, coordinate_units: tuple[float, float]
) -> None:
    """Equivalent units preserve a unique hand-computed coupled two-variable optimum."""
    first_unit, second_unit = coordinate_units
    result = simplex(
        [-2e-12 / first_unit, -1.0 / second_unit],
        0.0,
        [[row_unit * 1e-12 / first_unit, row_unit / second_unit]],
        [1.5 * row_unit],
        None,
        None,
        [0.0, 0.0],
        [1e12 * first_unit, second_unit],
    )
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(
        result.point, [1e12 * first_unit, 0.5 * second_unit], rtol=1e-9, atol=0.0
    )
    assert result.objective_value == pytest.approx(-2.5, abs=1e-9)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_simplex_constraint_implied_wide_ranges_preserve_material_costs(row_unit: float) -> None:
    """Ranges implied by inequalities receive the same coordinate conditioning as a box."""
    result = simplex(
        [-1e-12, -1.0],
        0.0,
        [[row_unit * 1e-12, 0.0], [0.0, row_unit]],
        [row_unit, row_unit],
        None,
        None,
        [0.0, 0.0],
        None,
    )
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [1e12, 1.0], rtol=1e-9, atol=0.0)
    assert result.objective_value == pytest.approx(-2.0, abs=1e-9)


def test_simplex_does_not_discard_a_small_unbounded_improving_direction() -> None:
    """An improving reduced cost requires a pivot or an unbounded result."""
    result = simplex([-1e-20, -1.0], 0.0, None, None, None, None, [0.0, 0.0], [np.inf, 1.0])
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success


def test_simplex_scaled_coordinates_keep_one_total_pivot_budget() -> None:
    """Coordinate conditioning grants no extra work after a bounded first pivot."""
    result = simplex(
        [-1e-12, -1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0, 0.0],
        [1e12, 1.0],
        options=SimplexOptions(max_iterations=1),
    )
    assert result.n_iterations <= 1
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)


@pytest.mark.parametrize("first_unit", [1e-12, 1.0, 1e12])
def test_semidefinite_qp_retains_material_null_descent_across_coordinate_units(
    first_unit: float,
) -> None:
    """A tiny null-space slope over a wide box must reach its bounding optimum."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12 / first_unit, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12 * first_unit, 1.0]),
    )
    result = solve_quadratic_program(program, [5e11 * first_unit, 0.5])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, [1e12 * first_unit, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)
    np.testing.assert_allclose(result.history[-1].point, result.point, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_semidefinite_qp_coupled_limit_respects_scaled_constraint_rows(row_unit: float) -> None:
    """A real affine (linear terms plus a constant) restriction blocks the null-space descent at its
    analytic limit.
    """
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12, 1.0]),
        inequality_matrix=np.array([[row_unit * 1e-12, 0.0]]),
        inequality_rhs=np.array([0.75 * row_unit]),
    )
    result = solve_quadratic_program(program, [5e11, 0.5])
    assert result.success
    np.testing.assert_allclose(result.point, [7.5e11, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-0.75, abs=1e-9)


def test_scaled_semidefinite_qp_keeps_retention_and_iteration_budget_independent() -> None:
    """A one-iteration cap cannot turn a partial null-space step into an optimum."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]), np.array([-1e-12, 0.0]), 0.0, Bounds([0.0, -1.0], [1e12, 1.0])
    )
    result = solve_quadratic_program(
        program, [5e11, 0.5], options=ActiveSetOptions(max_iterations=1, save_tableau=False)
    )
    assert result.n_iterations <= 1
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert not result.history
    assert result.objective_value < -0.5


@pytest.mark.parametrize(
    "quadratic", [np.diag([-1e-20, 1.0]), np.array([[1e20, 1.0], [1.0, 0.99e-20]])]
)
def test_convex_qp_rejects_material_indefiniteness_hidden_by_coefficient_units(
    quadratic: FloatArray,
) -> None:
    """Reject negative curvature even when another coefficient has a much larger magnitude."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(quadratic, np.zeros(2), 0.0, Bounds([0.0, -1.0], [1e12, 1.0]))


def test_convex_qp_rejects_pair_coupling_before_spectral_norm_overflow() -> None:
    """Reject invalid unit-diagonal coupling before spectral-norm overflow changes the tolerance."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[1.0, 1e308, 1e308], [1e308, 1.0, 1e308], [1e308, 1e308, 1.0]]),
            np.zeros(3),
            0.0,
            Bounds([-1.0] * 3, [1.0] * 3),
        )


def test_convex_qp_rejects_a_representable_negative_subnormal_diagonal() -> None:
    """A negative coefficient with a material wide-box effect remains nonconvex."""
    smallest = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.diag([-smallest, 1.0]),
            np.zeros(2),
            0.0,
            Bounds([-1e162, -1.0], [1e162, 1.0]),
        )


@pytest.mark.parametrize("zero_diagonal", [False, True])
def test_convex_qp_rejects_asymmetric_subnormal_negative_curvature(zero_diagonal: bool) -> None:
    """Reject symmetric coupling whose half-coefficient cannot be represented."""
    smallest = np.nextafter(0.0, 1.0)
    block = (
        [[0.0, smallest], [0.0, smallest]]
        if zero_diagonal
        else [[2.0 * smallest, 5.0 * smallest], [0.0, 2.0 * smallest]]
    )
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(np.array(block), np.zeros(2), 0.0, Bounds([-1e162] * 2, [1e162] * 2))


def test_convex_qp_accepts_exact_subnormal_antisymmetric_cancellation() -> None:
    """Opposite offdiagonal coefficients cancel and retain a valid convex scalar optimum.

    Only the symmetric matrix part contributes to a real scalar quadratic form.
    """
    smallest = np.nextafter(0.0, 1.0)
    program = QuadraticProgram(
        np.array([[0.0, smallest], [-smallest, smallest]]),
        np.array([0.0, -2.0 * smallest]),
        0.0,
        Bounds([-1.0, -1.0], [1.0, 1.0]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    assert result.point[1] == pytest.approx(1.0, abs=1e-9)
    assert result.objective_value < 0.0


def test_native_qp_removes_huge_antisymmetric_terms_from_all_objective_records() -> None:
    """Mathematically cancelling coefficients preserve literal initial/final/batched values.

    Antisymmetric terms cancel mathematically before objective products are formed.
    """
    program = QuadraticProgram(
        np.array([[1.0, 1e308], [-1e308, 1.0]]),
        np.array([-2.0, -2.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.25, -0.75])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [1.0, 1.0], atol=1e-9)
    assert result.initial_objective_value == pytest.approx(1.625, abs=1e-9)
    assert result.objective_value == pytest.approx(-2.0, abs=1e-9)
    assert result.history[-1].objective_value == pytest.approx(-2.0, abs=1e-9)
    np.testing.assert_allclose(
        result.problem.objective(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]])),
        [0.0, -2.0, 3.0],
        atol=1e-9,
    )


def test_scipy_adapter_reuses_the_coherent_symmetric_quadratic_model() -> None:
    """Python model evaluation remains consistent when a SciPy adapter consumes it."""
    program = QuadraticProgram(
        np.array([[1.0, 1e308], [-1e308, 1.0]]),
        np.array([-2.0, -2.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    native = solve_quadratic_program(program, [0.25, -0.75])
    adapted = scipy_minimize(native.problem, gradient=lambda point: 2.0 * point - 2.0)
    assert adapted.success
    np.testing.assert_allclose(adapted.point, [1.0, 1.0], atol=1e-7)
    assert adapted.initial_objective_value == pytest.approx(1.625, abs=1e-9)
    assert adapted.objective_value == pytest.approx(-2.0, abs=1e-9)
    assert adapted.history[-1].objective_value == pytest.approx(-2.0, abs=1e-9)


def test_symmetric_quadratic_model_rejects_an_unrepresentable_subnormal_midpoint() -> None:
    """Reject a symmetric quadratic coefficient that cannot be represented without value loss."""
    smallest = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[2.0 * smallest, smallest], [0.0, 2.0 * smallest]]),
            np.zeros(2),
            0.0,
            Bounds([-1e162] * 2, [1e162] * 2),
        )


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_half_quadratic_conversion_rejects_a_lost_nonzero_coefficient(sign: float) -> None:
    """Reject convention conversion that loses a nonzero quadratic coefficient.

    The one-half convention must preserve represented curvature or report that conversion is
    unavailable.
    """
    coefficients = ProgramCoefficients(
        quadratic=np.diag([sign * np.nextafter(0.0, 1.0), 1.0]),
        linear=np.zeros(2),
        constant=0.0,
        equality=np.empty((0, 2)),
        equality_bound=np.empty(0),
        inequality=np.empty((0, 2)),
        inequality_bound=np.empty(0),
    )
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram.from_coefficients(coefficients, Bounds([-1e162, -1.0], [1e162, 1.0]))


@pytest.mark.parametrize("scale", [np.nextafter(0.0, 1.0), 1e-20])
def test_convex_qp_rejects_an_indefinite_tiny_block_beside_unit_curvature(scale: float) -> None:
    """Reject negative curvature in a tiny block even when another block has unit curvature."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[1.0, 0.0, 0.0], [0.0, scale, 2.0 * scale], [0.0, 2.0 * scale, scale]]),
            np.zeros(3),
            0.0,
            Bounds([-1.0, -1e162, -1e162], [1.0, 1e162, 1e162]),
        )


def test_symmetric_coefficient_average_retains_subnormal_signs_and_offdiagonal_mean() -> None:
    """Subnormal diagonal signs and a representable offdiagonal average survive scaling."""
    smallest = np.nextafter(0.0, 1.0)
    symmetric = _symmetric_part(np.array([[smallest, 2.0 * smallest], [4.0 * smallest, -smallest]]))
    assert symmetric[0, 0] > 0.0
    assert symmetric[1, 1] < 0.0
    assert 2.0 * smallest < symmetric[0, 1] < 4.0 * smallest
    assert 2.0 * smallest < symmetric[1, 0] < 4.0 * smallest


def test_symmetric_coefficient_average_avoids_large_finite_sum_overflow() -> None:
    """Finite asymmetric coefficients retain a finite literal symmetric mean."""
    symmetric = _symmetric_part(np.array([[1.6e308, 1.6e308], [8e307, 1.6e308]]))
    assert np.all(np.isfinite(symmetric))
    np.testing.assert_allclose(
        symmetric, [[1.6e308, 1.2e308], [1.2e308, 1.6e308]], rtol=1e-14, atol=0.0
    )


@pytest.mark.parametrize(
    "quadratic,linear,expected,objective",
    [
        (np.diag([0.1, 0.2]), np.array([-0.3, -0.5]), [1.5, 1.25], -0.5375),
        (
            np.array([[2.0, 0.1], [0.1, 1.5]]),
            np.array([-1.0, -2.0]),
            [0.21739130434782608, 0.6521739130434783],
            -0.7608695652173912,
        ),
    ],
)
def test_positive_curvature_certifies_an_unbounded_coordinate_optimum(
    quadratic: FloatArray,
    linear: FloatArray,
    expected: list[float],
    objective: float,
) -> None:
    """Positive curvature bounds the effect of small remaining gradients without requiring finite
    coordinate bounds.
    """
    program = QuadraticProgram(quadratic, linear, 0.0, Bounds([-np.inf, -np.inf], [np.inf, np.inf]))
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, expected, rtol=1e-9, atol=1e-10)
    assert result.objective_value == pytest.approx(objective, abs=1e-9)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_quadratic_feasibility_repair_uses_constraint_and_coordinate_units(row_unit: float) -> None:
    """An infeasible wide-coordinate start is repaired independently of affine (linear terms plus a
    constant) row units."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12, 1.0]),
        inequality_matrix=np.array([[row_unit * 1e-12, 0.0]]),
        inequality_rhs=np.array([0.75 * row_unit]),
    )
    result = solve_quadratic_program(program, [9e11, 0.5])
    assert result.success
    assert result.initial_point[0] <= 7.5e11 + 100.0
    np.testing.assert_allclose(result.point, [7.5e11, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-0.75, abs=1e-9)


@pytest.mark.parametrize("stop_early", [False, True])
def test_bayesian_zero_history_keeps_actual_work_and_current_callback_records(
    stop_early: bool,
) -> None:
    """No-history mode preserves evaluated rows, completed cycles and stop decisions."""
    objective_rows = 0
    constraint_rows = 0
    observed_iterations: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count real objective rows and return a known quadratic value."""
        nonlocal objective_rows
        objective_rows += len(points)
        return points[:, 0] ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count directly evaluated rows on a harmless inequality."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    def equality(points: FloatArray) -> FloatArray:
        """Count the separate equality callback on an identically feasible residual."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return np.zeros(len(points))

    def callback(record: IterationRecord) -> bool:
        """Observe each public current record even when no record is retained."""
        observed_iterations.append(record.iteration)
        assert record.objective_value == pytest.approx(0.16, abs=1e-9)
        np.testing.assert_allclose(record.point, [0.4], atol=1e-9)
        return stop_early

    result = bayesian_optimization(
        OptimizationProblem(
            objective,
            [[0.8]],
            Bounds([0.0], [1.0]),
            NonlinearConstraints(inequality=inequality, equality=equality),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=2,
            trial_batch_size=1,
            history_limit=0,
            allow_repeated_evaluations=True,
            stop_callback=callback,
        ),
        sampling_function=lambda bounds, count, generator, phase: np.full((count, 1), 0.4),
        acquisition_optimizer=lambda objective, start, bounds, constraints: start,
    )
    expected_iterations = 1 if stop_early else 2
    assert not result.history
    assert result.n_iterations == expected_iterations
    assert observed_iterations == list(range(1, expected_iterations + 1))
    assert result.counts.objective == objective_rows == expected_iterations + 1
    assert result.counts.constraints == constraint_rows
    assert result.feasible
    assert not result.success and not result.converged
    assert result.useful_completion is (not stop_early)
    assert result.status is (
        OptimizationStatus.STOPPED if stop_early else OptimizationStatus.MAX_ITERATIONS
    )


@pytest.mark.parametrize("constraint_residual,expected", [(-1.0, True), (5e-7, False)])
def test_bayesian_success_requires_a_final_feasible_threshold_certificate(
    constraint_residual: float,
    expected: bool,
) -> None:
    """Initial threshold attainment survives only the configured final feasibility check."""
    result = bayesian_optimization(
        OptimizationProblem(
            lambda x: x[:, 0] ** 2,
            [[0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(
                inequality=lambda x: np.full(len(x), constraint_residual), tolerance=1e-10
            ),
        ),
        options=BayesianOptions(
            initial_evaluations=1, max_iterations=0, objective_threshold=0.0, history_limit=0
        ),
    )
    assert result.success is expected
    assert result.converged is expected
    assert result.useful_completion is expected
    assert result.feasible is expected
    assert result.n_iterations == 0
    assert result.counts.objective == 1
    assert result.status is (
        OptimizationStatus.OBJECTIVE_THRESHOLD if expected else OptimizationStatus.MAX_ITERATIONS
    )


@pytest.mark.parametrize(
    "linear,constant,expected,objective",
    [
        ([-1e-20, -1.0], 0.0, [0.5, 0.5], -0.25),
        ([-2e-20, 0.0], 1e-20, [1.0, 0.0], 0.0),
        ([-1e-10, -1.0], 0.0, [5e9, 0.5], -0.5),
    ],
)
def test_anisotropic_positive_curvature_is_never_an_unbounded_ray(
    linear: list[float],
    constant: float,
    expected: list[float],
    objective: float,
) -> None:
    """Strictly positive tiny curvature retains its finite literal minimizer.

    Strictly positive curvature gives a finite stationary point along that direction.
    """
    program = QuadraticProgram(
        np.diag([1e-20, 1.0]),
        np.array(linear),
        constant,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, expected, rtol=1e-9, atol=1e-10)
    assert result.objective_value == pytest.approx(objective, abs=1e-28 if constant else 1e-10)


@pytest.mark.parametrize("unit", [1e-10, 1.0, 1e10])
def test_anisotropic_positive_curvature_preserves_equivalent_coordinate_units(unit: float) -> None:
    """Coordinate-unit changes preserve the same material convex optimum."""
    program = QuadraticProgram(
        np.diag([1e-20 / unit**2, 1.0]),
        np.array([-1e-10 / unit, -1.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, [5e9 * unit, 0.5], rtol=1e-9, atol=1e-10)
    assert result.objective_value == pytest.approx(-0.5, abs=1e-10)


def test_true_flat_curvature_still_exposes_an_unbounded_linear_ray() -> None:
    """A zero eigenvalue keeps its mathematically unbounded tiny linear slope.

    A nonzero linear improvement along zero curvature has no finite unconstrained minimum.
    """
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-20, 0.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success


def test_rank_deficient_positive_curvature_retains_an_unrestricted_optimum() -> None:
    """A flat tangent with no linear gain does not invent an unbounded ray."""
    program = QuadraticProgram(
        np.ones((2, 2)), np.array([-1.0, -1.0]), 0.0, Bounds([-np.inf, -np.inf], [np.inf, np.inf])
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    assert np.sum(result.point) == pytest.approx(0.5, abs=1e-9)
    assert result.objective_value == pytest.approx(-0.25, abs=1e-9)


@pytest.mark.parametrize("curvature,expected_ray", [(2e-20, False), (0.0, True)])
def test_quadratic_tangent_helper_distinguishes_tiny_positive_and_zero_curvature(
    curvature: float,
    expected_ray: bool,
) -> None:
    """The independent direction helper preserves positive curvature over a true flat ray."""
    direction, multipliers, ray = _quadratic_tangent_step(
        np.diag([curvature, 2.0]), np.array([-2e-20, 0.0]), np.empty((0, 2))
    )
    np.testing.assert_allclose(direction, [1.0, 0.0], atol=1e-10)
    assert ray is expected_ray
    assert multipliers.size == 0


def test_quadratic_tangent_helper_respects_a_working_constraint_on_the_tiny_curvature() -> None:
    """A fixed tangent coordinate yields the hand-computed free step and multiplier."""
    direction, multipliers, ray = _quadratic_tangent_step(
        np.diag([2e-20, 2.0]), np.array([-2e-20, -2.0]), np.array([[1.0, 0.0]])
    )
    np.testing.assert_allclose(direction, [0.0, 1.0], atol=1e-10)
    np.testing.assert_allclose(multipliers, [2e-20], rtol=1e-9, atol=0.0)
    assert not ray
