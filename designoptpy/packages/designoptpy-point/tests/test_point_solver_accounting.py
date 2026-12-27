# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check evaluation counts, hard budgets, and final feasibility checks across solvers.

Also check stop callbacks and the retention of iteration history.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    ControlledRandomSearchOptions,
    EvaluationBudgetExceededError,
    MultiobjectiveBayesianOptions,
    NaturalEvolutionStrategyOptions,
    NonlinearBranchAndBoundResult,
    OuterApproximationResult,
    SpatialBranchAndBoundResult,
    ant_colony,
    artificial_bee_colony,
    basin_hopping,
    controlled_random_search,
    describe_solver,
    esch,
    multiobjective_bayesian_optimization,
    multistart,
    natural_evolution_strategy,
    radial_basis_optimization,
    random_forest_optimization,
    simplicial_homology_global_optimization,
    simulated_annealing,
    solve,
    stochastic_ranking_evolution_strategy,
    stogo,
    tree_parzen_estimator,
)
from designoptpy.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designoptpy.point.methods.augmented_lagrangian import augmented_lagrangian
from designoptpy.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designoptpy.point.methods.bobyqa import bobyqa
from designoptpy.point.methods.cobyla import cobyla
from designoptpy.point.methods.cobyqa import cobyqa
from designoptpy.point.methods.conjugate_gradient import conjugate_gradient
from designoptpy.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.methods.feasible_directions import feasible_directions
from designoptpy.point.methods.filter_sqp import filter_sqp
from designoptpy.point.methods.generalized_reduced_gradient import generalized_reduced_gradient
from designoptpy.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designoptpy.point.methods.gradient_projection import gradient_projection
from designoptpy.point.methods.implicit_filtering import implicit_filtering
from designoptpy.point.methods.interior_point import interior_point
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designoptpy.point.methods.lincoa import lincoa
from designoptpy.point.methods.method_of_moving_asymptotes import method_of_moving_asymptotes
from designoptpy.point.methods.modified_newton import modified_newton
from designoptpy.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designoptpy.point.methods.newuoa import newuoa
from designoptpy.point.methods.pareto_search import ParetoSearchOptions, pareto_search
from designoptpy.point.methods.particle_swarm import ParticleSwarmOptions, particle_swarm
from designoptpy.point.methods.penalty_barrier import penalty_barrier
from designoptpy.point.methods.powell_conjugate_directions import powell_conjugate_directions
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.reduced_hessian_sqp import reduced_hessian_sqp
from designoptpy.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designoptpy.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designoptpy.point.methods.sequential_quadratic_programming import (
    sequential_quadratic_programming,
)
from designoptpy.point.methods.spectral_projected_gradient import spectral_projected_gradient
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.methods.subplex import subplex
from designoptpy.point.methods.truncated_newton import truncated_newton
from designoptpy.point.methods.trust_region import TrustRegionOptions, trust_region
from designoptpy.point.methods.trust_region_sqp import trust_region_sqp
from designoptpy.point.methods.uobyqa import uobyqa
from designoptpy.point.options import (
    ConjugateGradientOptions,
    LocalOptions,
    ModifiedNewtonOptions,
    PopulationOptions,
    QuasiNewtonOptions,
)
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationCounts,
    IterationRecord,
    LineSearchResult,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


@pytest.mark.parametrize(
    "solver", [artificial_bee_colony, ant_colony, stochastic_ranking_evolution_strategy]
)
@pytest.mark.parametrize("cap", [0, 2, 3])
def test_fixed_box_without_initial_rows_uses_the_only_design(
    solver: Callable[..., OptimizationResult], cap: int
) -> None:
    """An unused callback row suffices for completion after the only possible observation."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        np.empty((0, 1)),
        [1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 1),
        evaluation_budget=EvaluationBudget(total=cap),
    )
    result = solver(problem)
    assert_allclose(result.point, [1.0])
    assert result.counts.objective == result.counts.constraints == int(cap >= 2)
    assert not result.success and result.budget_exhausted == (cap <= 2)
    expected = (
        OptimizationStatus.MAX_EVALUATIONS if cap <= 2 else OptimizationStatus.EVALUATIONS_COMPLETED
    )
    assert result.status == expected


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return the squared distance to (0.25, -0.5) on [-2, 2] in each coordinate."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return min (x - 2)**2 subject to x <= 1 on [0, 3], whose optimum x = 1 is active."""

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


@pytest.mark.parametrize(
    "solver, options",
    [
        (
            "controlled-random-search",
            ControlledRandomSearchOptions(population_size=2, max_iterations=1, rng=3),
        ),
        (
            "natural-evolution-strategy",
            NaturalEvolutionStrategyOptions(population_size=16, max_iterations=1, rng=3),
        ),
    ],
)
def test_finite_candidate_outranks_a_rejected_merit(
    solver: str, options: ControlledRandomSearchOptions | NaturalEvolutionStrategyOptions
) -> None:
    """A feasible design with rejected merit cannot displace a finite infeasible observation."""
    initial = [[-0.5], [0.5]] if solver == "controlled-random-search" else [[-0.5]]
    problem = OptimizationProblem.from_bounds(
        lambda x: PenalizedObjectiveValues(np.where(x[:, 0] <= 0.0, np.inf, x[:, 0] ** 2)),
        initial,
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0]),
    )
    result = solve(problem, solver, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.point[0] > 0.0 and result.feasible is False
    assert result.objective_value == pytest.approx(result.point[0] ** 2)


@pytest.mark.parametrize(
    "solver", ["nonlinear-branch-and-bound", "outer-approximation", "spatial-branch-and-bound"]
)
@pytest.mark.parametrize(("cap", "logged"), [(0, True), (50, True), (50, False)])
def test_mixed_search_shares_one_budget_and_releases_callbacks(
    solver: str, cap: int, logged: bool
) -> None:
    """Inspecting a local or relaxed solution must not spend the finished search budget."""
    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count every design, including derivative probes in continuous solves."""
        nonlocal rows
        rows += len(points)
        return (points[:, 0] - 1.4) ** 2 + (points[:, 1] - 0.2) ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0, 0.0],
        [0.0, -1.0],
        [2.0, 1.0],
        integer_variables=[0],
        evaluation_budget=EvaluationBudget(total=cap),
    )
    if logged:
        result = solve(problem, solver, log_evaluations=True)
    else:
        method, _ = describe_solver(solver).load()
        result = solve(problem, method)
    assert isinstance(
        result,
        (NonlinearBranchAndBoundResult, OuterApproximationResult, SpatialBranchAndBoundResult),
    )
    assert rows == result.counts.objective <= cap
    if cap == 0:
        assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
        assert not result.local_runs
        return
    runs = result.local_runs
    if isinstance(result, SpatialBranchAndBoundResult):
        runs += result.relaxation_runs
    assert runs
    for run in runs:
        local = run.result
        if np.isfinite(local.objective_value):
            assert_allclose(local.merit_function(local.point), [local.objective_value])


@pytest.mark.parametrize("solver", [scipy_minimize, sequential_linear_programming])
def test_counts_cover_actual_objective_and_constraint_rows(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Counts match the rows and batches that the callbacks see, and the elapsed time is finite."""
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and batches of (x - 0.7)**2."""
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 0.7) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows and batches of the residual x - 0.8."""
        rows["constraints"] += len(points)
        batches["constraints"] += 1
        return points[:, :1] - 0.8

    problem = OptimizationProblem.from_bounds(
        objective, [[0.2]], [0.0], [1.0], constraints=NonlinearConstraints(inequality=inequality)
    )
    options = (
        SlpOptions(max_iterations=1)
        if solver is sequential_linear_programming
        else ScipyMinimizeOptions(scipy_options={"maxiter": 2})
    )
    result = solver(problem, options=options)
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]
    assert result.counts.objective_batches == batches["objective"]
    assert result.counts.constraint_batches == batches["constraints"]
    assert rows["objective"] > 0 and rows["constraints"] > 0
    assert result.elapsed_seconds is not None
    assert 0.0 <= result.elapsed_seconds < np.inf


@pytest.mark.parametrize(
    "solver,controls",
    [
        (steepest_descent, LocalOptions),
        (conjugate_gradient, ConjugateGradientOptions),
        (quasi_newton, QuasiNewtonOptions),
        (modified_newton, ModifiedNewtonOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (sampling_optimization, SamplingOptions),
    ],
)
def test_counts_match_rows_seen_by_separate_callbacks(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
) -> None:
    """Counts include the rows of separate inequality and equality callbacks."""
    observed = {"objective": 0, "inequality": 0, "equality": 0}

    def objective(x: FloatArray) -> FloatArray:
        """Count rows of x**2."""
        observed["objective"] += len(x)
        return x[:, 0] ** 2

    def inequality(x: FloatArray) -> FloatArray:
        """Count rows of the residual x - 1, which holds on all of [0, 1]."""
        observed["inequality"] += len(x)
        return x[:, 0] - 1.0

    def equality(x: FloatArray) -> FloatArray:
        """Count rows of the zero equality, which holds everywhere."""
        observed["equality"] += len(x)
        return np.zeros(len(x))

    problem = OptimizationProblem.from_bounds(
        objective,
        [[0.5]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality, equality=equality),
    )
    options = (
        controls(max_evaluations=3, batch_size=2)
        if issubclass(controls, SamplingOptions)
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
        (steepest_descent, LocalOptions),
        (conjugate_gradient, ConjugateGradientOptions),
        (quasi_newton, QuasiNewtonOptions),
        (modified_newton, ModifiedNewtonOptions),
        (differential_evolution, DifferentialEvolutionOptions),
    ],
)
@pytest.mark.parametrize("tolerance,residual,expected", [(1e-10, 5e-7, False), (1e-3, 5e-5, True)])
@pytest.mark.parametrize("callback_kind", ["inequality", "equality"])
def test_final_feasibility_uses_both_configured_channels(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions],
    tolerance: float,
    residual: float,
    expected: bool,
    callback_kind: str,
) -> None:
    """The final check compares inequality and equality residuals with the configured tolerance."""
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), residual if callback_kind == "inequality" else -1.0),
        equality=lambda x: np.full(len(x), residual if callback_kind == "equality" else 0.0),
        tolerance=tolerance,
    )
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)), [[0.5]], [0.0], [1.0], constraints=constraints
    )
    result = solver(problem, options=controls(max_iterations=1))
    assert result.feasible is expected
    assert result.success is expected
    # An infeasible population cannot converge, so it reaches its iteration limit instead.
    infeasible_status = (
        OptimizationStatus.MAX_ITERATIONS
        if solver is differential_evolution
        else OptimizationStatus.INFEASIBLE
    )
    assert result.status is (OptimizationStatus.CONVERGED if expected else infeasible_status)


@pytest.mark.parametrize(
    "method",
    [
        "sampling",
        "pareto_search",
        "multiobjective_bayesian",
        "bayesian",
        "steepest_descent",
        "differential_evolution",
    ],
)
def test_budget_stop_is_never_success(method: str) -> None:
    """A feasible run that ends at its iteration or evaluation budget is not a success."""
    # Without constraints every result is feasible. Generated sampling spends its whole
    # max_evaluations cap, so it is an evaluation-budget stop too.
    scalar = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [0.8], [0.0], [1.0]
    )
    result: OptimizationResult | MultiobjectiveOptimizationResult
    if method == "sampling":
        result = sampling_optimization(scalar, options=SamplingOptions(max_evaluations=3, rng=1))
    elif method in ("pareto_search", "multiobjective_bayesian"):
        tradeoff = OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
            [[0.0], [1.0]],
            [0.0],
            [1.0],
        )
        if method == "pareto_search":
            result = pareto_search(
                tradeoff,
                options=ParetoSearchOptions(
                    max_iterations=2, population_size=4, rng=default_rng(5)
                ),
            )
        else:
            result = multiobjective_bayesian_optimization(
                tradeoff,
                options=MultiobjectiveBayesianOptions(
                    initial_evaluations=2, max_evaluations=2, rng=5
                ),
            )
    elif method == "bayesian":
        result = bayesian_optimization(
            scalar, options=BayesianOptions(initial_evaluations=1, max_iterations=0)
        )
    elif method == "steepest_descent":
        result = steepest_descent(scalar, options=LocalOptions(max_iterations=1))
    else:
        result = differential_evolution(
            scalar,
            options=DifferentialEvolutionOptions(
                max_iterations=1, population_size=5, rng=default_rng(7)
            ),
        )
    assert result.status in (OptimizationStatus.MAX_ITERATIONS, OptimizationStatus.MAX_EVALUATIONS)
    assert result.feasible
    assert not result.success


def test_hard_budget_reports_nonconvergence_without_exceeding_callback_rows() -> None:
    """A denied next batch returns the incumbent with MAX_EVALUATIONS and no extra rows."""
    observed: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record rows and return x**2."""
        observed.extend(points[:, 0])
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective, [[0.5]], [-1.0], [1.0], evaluation_budget=EvaluationBudget(total=1)
    )
    # The budget admits only the start x = 0.5, whose objective is 0.25.
    outcome = scipy_minimize(problem)
    assert len(observed) == outcome.counts.objective == 1
    assert outcome.status.value == "max_evaluations"
    assert not outcome.success
    np.testing.assert_allclose(outcome.point, [0.5], atol=1e-12)
    assert outcome.objective_value == pytest.approx(0.25)


def test_native_budget_includes_derivative_and_line_search_rows() -> None:
    """Gradient probes and line-search trials share the hard budget of a native method."""
    rows: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record rows and return x**2."""
        rows.extend(points[:, 0])
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective, [[0.5]], [-1.0], [1.0], evaluation_budget=EvaluationBudget(total=3)
    )
    # Three rows pay for the start and two central gradient probes. The first line-search
    # trial does not fit, so the run returns the start with MAX_EVALUATIONS.
    result = steepest_descent(problem, options=LocalOptions(max_iterations=3))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert len(rows) == result.counts.objective == 3
    assert_allclose(result.point, [0.5], atol=0.0)
    assert result.objective_value == pytest.approx(0.25)
    assert result.n_iterations == 0
    assert result.feasible is True


@pytest.mark.parametrize(
    "solver",
    [
        steepest_descent,
        conjugate_gradient,
        quasi_newton,
        modified_newton,
        limited_memory_bfgs,
        trust_region,
        powell_conjugate_directions,
        cobyla,
        uobyqa,
        newuoa,
        bobyqa,
        lincoa,
        implicit_filtering,
        subplex,
        feasible_directions,
        interior_point,
        filter_sqp,
        generalized_reduced_gradient,
        trust_region_sqp,
        reduced_hessian_sqp,
        cobyqa,
        gradient_projection,
        truncated_newton,
        spectral_projected_gradient,
        differential_evolution,
        genetic_algorithm,
        particle_swarm,
        simulated_annealing,
        basin_hopping,
        multistart,
        simplicial_homology_global_optimization,
        radial_basis_optimization,
        tree_parzen_estimator,
        random_forest_optimization,
        controlled_random_search,
        stogo,
        esch,
        stochastic_ranking_evolution_strategy,
        natural_evolution_strategy,
        artificial_bee_colony,
        ant_colony,
        partial(bayesian_optimization, options=BayesianOptions(initial_evaluations=1)),
        partial(sampling_optimization, options=SamplingOptions(max_evaluations=4, rng=3)),
    ],
    ids=[
        "steepest_descent",
        "conjugate_gradient",
        "quasi_newton",
        "modified_newton",
        "limited_memory_bfgs",
        "trust_region",
        "powell_conjugate_directions",
        "cobyla",
        "uobyqa",
        "newuoa",
        "bobyqa",
        "lincoa",
        "implicit_filtering",
        "subplex",
        "feasible_directions",
        "interior_point",
        "filter_sqp",
        "generalized_reduced_gradient",
        "trust_region_sqp",
        "reduced_hessian_sqp",
        "cobyqa",
        "gradient_projection",
        "truncated_newton",
        "spectral_projected_gradient",
        "differential_evolution",
        "genetic_algorithm",
        "particle_swarm",
        "simulated_annealing",
        "basin_hopping",
        "multistart",
        "simplicial_homology_global_optimization",
        "radial_basis_optimization",
        "tree_parzen_estimator",
        "random_forest_optimization",
        "controlled_random_search",
        "stogo",
        "esch",
        "stochastic_ranking_evolution_strategy",
        "natural_evolution_strategy",
        "artificial_bee_colony",
        "ant_colony",
        "bayesian_optimization",
        "sampling_optimization",
    ],
)
def test_zero_budget_returns_the_initial_design_without_an_objective(
    solver: Callable[..., OptimizationResult],
) -> None:
    """A zero budget returns the start with a NaN objective, feasible None, and MAX_EVALUATIONS."""
    limit = np.inf if solver in (uobyqa, newuoa) else 1.0
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        [-limit],
        [limit],
        evaluation_budget=EvaluationBudget(total=0),
    )
    # Population methods return their first planned row, which is the supplied start.
    result = solver(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert_allclose(result.point, [0.5], atol=0.0)
    assert np.isnan(result.objective_value)
    assert result.feasible is None
    assert result.counts.objective == 0


@pytest.mark.parametrize(
    "solver",
    [
        partial(
            differential_evolution,
            options=DifferentialEvolutionOptions(population_size=4, max_iterations=3, rng=45),
        ),
        partial(
            genetic_algorithm,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=3, rng=45),
        ),
        partial(
            particle_swarm,
            options=ParticleSwarmOptions(population_size=4, max_iterations=3, rng=45),
        ),
    ],
    ids=["differential_evolution", "genetic_algorithm", "particle_swarm"],
)
def test_finite_budget_qualifies_a_population_design_without_a_new_constraint_row(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Under a finite budget, the final check reuses a population design's constraint rows."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - np.array([0.2, 0.8])) ** 2, axis=1),
        [[0.95, 0.1]],
        [0.0, 0.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.9 - points[:, 0]),
        evaluation_budget=EvaluationBudget(total=1000),
    )
    # Each objective row costs one constraint row. The merit ignores the constraint, so the
    # returned design can be infeasible; the deterministic constraint gives one verdict.
    result = solver(problem, convergence_function=lambda state: False)
    assert result.counts.constraints == result.counts.objective
    assert result.feasible is bool(0.9 - result.point[0] <= 1e-6)


def test_conflicting_equal_population_observations_leave_feasibility_unavailable() -> None:
    """Equal population members with conflicting verdicts leave feasibility unavailable."""
    objective_batches: list[FloatArray] = []
    constraint_batches: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch; for four rows the first column is [2, 0, 3, 4], else one."""
        objective_batches.append(points.copy())
        first = np.array([2.0, 0.0, 3.0, 4.0]) if len(points) == 4 else np.ones(len(points))
        return np.column_stack((first, np.zeros(len(points))))

    def inequality(points: FloatArray) -> FloatArray:
        """Record the batch; for four rows return [-1, 1, 1, 1], else one per row."""
        constraint_batches.append(points.copy())
        return np.array([-1.0, 1.0, 1.0, 1.0]) if len(points) == 4 else np.ones(len(points))

    problem = OptimizationProblem.from_bounds(
        objective,
        np.zeros((4, 1)),
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=8),
    )
    # All four members are x = 0. The objective makes the second member best, and the
    # constraint holds only for the first row, so the verdicts conflict. The initial batches
    # spend the whole budget of eight rows, which denies the final constraint query.
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            population_size=4, max_iterations=1, population_tolerance=10.0, rng=0
        ),
    )
    population = np.zeros((4, 1))
    assert len(objective_batches) == 1
    assert np.array_equal(objective_batches[0], population)
    assert len(constraint_batches) == 1
    assert np.array_equal(constraint_batches[0], population)
    assert result.counts.objective == 4
    assert result.counts.constraints == 4
    assert_allclose(result.point, [0.0], atol=0.0)
    # Feasible-first selection takes the observation with the satisfied constraint row.
    assert result.objective_value == pytest.approx(2.0, abs=0.0)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    # Three members violate the constraint, so objective agreement cannot converge.
    assert result.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert result.feasible is None
    assert not result.success


def test_finite_budget_qualifies_a_constrained_result_by_its_own_record() -> None:
    """A result's own final_constraints qualify its design, not a later observation."""
    calls = [0]

    def inequality(points: FloatArray) -> FloatArray:
        """Return a violated residual at the first call and a satisfied one afterwards."""
        calls[0] += 1
        return np.full((len(points), 1), 1.0 if calls[0] == 1 else -1.0)

    def solver(problem: OptimizationProblem) -> ConstrainedOptimizationResult:
        """Accept the first observation of x = 0.5, then observe the design again."""
        point = np.array([0.5])
        rows = point.reshape(1, -1)
        value = float(np.asarray(problem.objective(rows)).reshape(-1)[0])
        accepted = problem.evaluate_constraints(rows)
        problem.objective(rows)
        problem.evaluate_constraints(rows)
        return ConstrainedOptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=1,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
            final_constraints=accepted,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=10),
    )
    # The constraint is violated at its first call only. The solver accepts that first
    # observation, so the converged result is infeasible, and the check spends no row.
    result = solve(problem, solver)
    assert result.feasible is False
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE
    assert calls[0] == 2
    assert result.counts.constraints == 2


def test_unlimited_budget_counts_the_same_rows_as_no_budget() -> None:
    """EvaluationBudget() with no total counts the same callback rows as no budget."""

    def solver(problem: OptimizationProblem) -> ConstrainedOptimizationResult:
        """Observe x = 0.5 once and return it with its constraint record."""
        point = np.array([0.5])
        rows = point.reshape(1, -1)
        value = float(np.asarray(problem.objective(rows)).reshape(-1)[0])
        return ConstrainedOptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=1,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
            final_constraints=problem.evaluate_constraints(rows),
        )

    def run(budget: EvaluationBudget | None) -> OptimizationResult:
        """Solve x**2 subject to x - 1 <= 0 on [0, 1] with the given budget, or None."""
        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            [[0.5]],
            [0.0],
            [1.0],
            constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
            evaluation_budget=budget,
        )
        result = solve(problem, solver)
        assert isinstance(result, OptimizationResult)
        return result

    # Only a finite budget lets the final check reuse the record. Both runs make one
    # counted final query: one objective row and two constraint rows.
    unbudgeted = run(None)
    unlimited = run(EvaluationBudget())
    assert unbudgeted.feasible is True
    assert unlimited.feasible is True
    assert (unbudgeted.counts.objective, unbudgeted.counts.constraints) == (1, 2)
    assert unlimited.counts == unbudgeted.counts


def test_non_finite_objective_batch_still_counts_as_feasibility_evidence() -> None:
    """An objective batch with a NaN value still records its constraint observations."""
    calls = [0]

    def objective(points: FloatArray) -> FloatArray:
        """Return x**2, with NaN at x = 0.9."""
        return np.where(points[:, 0] == 0.9, np.nan, points[:, 0] ** 2)

    def inequality(points: FloatArray) -> FloatArray:
        """Return a satisfied residual at the first call and a violated one afterwards."""
        calls[0] += 1
        return np.full((len(points), 1), -1.0 if calls[0] == 1 else 1.0)

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Observe x = 0.5 alone, then with the NaN row x = 0.9, and return it without a witness."""
        point = np.array([0.5])
        rows = point.reshape(1, -1)
        value = float(np.asarray(problem.objective(rows)).reshape(-1)[0])
        problem.evaluate_constraints(rows)
        pair = np.array([[0.5], [0.9]])
        problem.objective(pair)
        problem.evaluate_constraints(pair)
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=1,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
        )

    problem = OptimizationProblem.from_bounds(
        objective,
        [[0.5]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=10),
    )
    # x = 0.5 is observed feasible, then violated next to the NaN row x = 0.9. The
    # conflict forces a fresh, violated final query. Without the second observation,
    # three constraint rows would certify the design.
    result = solve(problem, solver)
    assert calls[0] == 3
    assert result.counts.objective == 3
    assert result.counts.constraints == 4
    assert result.feasible is False
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE


def test_sampling_qualifies_its_selected_row_without_a_new_constraint_row() -> None:
    """Sampling reads the observed verdict of its selected row and spends no constraint row."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.5),
    )
    # The selected 1.0 is an evaluated row, so the final check spends no fifth row.
    points = np.array([[0.0], [0.5], [1.0], [1.5]])
    result = sampling_optimization(problem, options=SamplingOptions(points=points, batch_size=2))
    assert_allclose(result.point, [1.0], atol=0.0)
    assert result.selected_observation_index == 2
    assert result.feasible is True
    assert result.counts.objective == 4
    assert result.counts.constraints == 4


def test_constraint_violation_reports_the_largest_raw_excess_of_the_returned_design() -> None:
    """constraint_violation is the raw excess of the returned design, or None without a verdict."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0],
        initial_design=[0.6],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, 0]),
    )
    # 0.4999995 violates 0.5 - x <= 0 by 5e-7, within the tolerance 1e-6, so it is returned.
    options = SamplingOptions(points=np.array([[0.4999995], [0.6]]))
    result = sampling_optimization(problem, options=options)
    assert_allclose(result.point, [0.4999995], atol=0.0)
    assert result.feasible is True
    assert result.constraint_violation == pytest.approx(5e-7, abs=1e-12)
    denied = sampling_optimization(
        replace(problem, evaluation_budget=EvaluationBudget(total=0)), options=options
    )
    assert denied.feasible is None
    assert denied.constraint_violation is None


def test_sampling_under_a_smaller_problem_budget_returns_max_evaluations() -> None:
    """A budget below the planned rows stops sampling with its incumbent and MAX_EVALUATIONS."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.5),
        evaluation_budget=EvaluationBudget(total=5),
    )
    # The first batch costs four rows; the next objective batch would exceed the total five.
    points = np.array([[0.0], [0.5], [1.0], [1.5]])
    result = sampling_optimization(problem, options=SamplingOptions(points=points, batch_size=2))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert_allclose(result.point, [0.5], atol=0.0)
    assert result.objective_value == pytest.approx(0.25, abs=0.0)
    assert result.feasible is True
    assert result.n_iterations == 1
    assert result.evaluated_points is not None
    assert result.evaluated_points.shape == (2, 1)
    assert "objective" in result.message
    assert result.counts.objective == 2
    assert result.counts.constraints == 2


def test_denied_final_feasibility_check_leaves_feasibility_unavailable() -> None:
    """A denied final constraint check gives feasible None and MAX_EVALUATIONS."""
    constraint_rows: list[float] = []

    def inequality(points: FloatArray) -> FloatArray:
        """Record rows and return x - 1; the spent budget should deny every call."""
        constraint_rows.extend(points[:, 0])
        return points[:, 0] - 1.0

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Evaluate only the start objective and return the start as CONVERGED."""
        point = problem.initial_design[0]
        values = problem.objective(point.reshape(1, -1))
        assert isinstance(values, np.ndarray)
        value = float(values[0])
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=1),
    )
    # The solver spends the only row on the objective, so the final check is denied.
    result = solve(problem, solver)
    assert result.feasible is None
    assert not result.success and not result.converged
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.CONVERGED
    assert constraint_rows == []
    assert result.counts.objective == 1


@pytest.mark.parametrize(
    "solver",
    [
        sequential_linear_programming,
        sequential_quadratic_programming,
        method_of_moving_asymptotes,
        penalty_barrier,
        augmented_lagrangian,
    ],
    ids=["slp", "sqp", "mma", "penalty_barrier", "augmented_lagrangian"],
)
def test_zero_budget_constrained_methods_return_the_initial_design_without_values(
    solver: Callable[..., ConstrainedOptimizationResult],
) -> None:
    """Constrained methods under a zero budget return the start without objective or residuals."""
    rows: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record every admitted row and return (x - 1)**2."""
        rows.extend(points[:, 0])
        return (points[:, 0] - 1.0) ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
        evaluation_budget=EvaluationBudget(total=0),
    )
    result = solver(problem)
    assert isinstance(result, ConstrainedOptimizationResult)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert_allclose(result.point, [0.0], atol=0.0)
    assert np.isnan(result.objective_value)
    assert result.final_constraints is None
    assert result.feasible is None
    assert result.n_iterations == 0
    assert rows == []
    assert result.counts.objective == result.counts.constraints == 0


@pytest.mark.parametrize(
    "solver",
    [
        sequential_linear_programming,
        sequential_quadratic_programming,
        method_of_moving_asymptotes,
    ],
    ids=["slp", "sqp", "mma"],
)
def test_denied_initial_constraint_batch_keeps_the_observed_start_objective(
    solver: Callable[..., ConstrainedOptimizationResult],
) -> None:
    """A denied start constraint batch keeps the charged start objective; feasible is None."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [0.0],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
        evaluation_budget=EvaluationBudget(total=1),
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert_allclose(result.point, [0.0], atol=0.0)
    # (x - 1)**2 at the start x = 0 is 1, and the budget charged that row.
    assert result.objective_value == 1.0
    assert result.initial_objective_value == 1.0
    assert result.final_constraints is None
    assert result.feasible is None
    assert result.n_iterations == 0
    assert result.counts.objective == 1
    assert result.counts.constraints == 0


def test_denied_stationarity_check_reports_a_budget_stop_at_the_accepted_design() -> None:
    """A denied stationarity check gives MAX_EVALUATIONS at the accepted design."""

    def problem_with(budget: EvaluationBudget | None) -> OptimizationProblem:
        """Return min (x - 0.6)**2 subject to x <= 0.5 on [-2, 2] with the given budget."""
        return OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.6) ** 2,
            [0.0],
            [-2.0],
            [2.0],
            constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
            evaluation_budget=budget,
        )

    def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Return the analytic gradient 2 (x - 0.6), so the check needs no objective probes."""
        return 2.0 * (point - 0.6)

    # The run ends at the design of its last linearization, so the default check would reuse
    # those derivatives and need no probe row. A fresh check keeps the denied path testable.
    fresh_check = SlpOptions(reuse_final_derivatives=False)
    reference = sequential_linear_programming(
        problem_with(None), options=fresh_check, gradient_function=gradient
    )
    assert reference.status is OptimizationStatus.CONVERGED
    # The check reuses the first gradient and the residuals at x = 0.5, so it needs two
    # constraint probe rows. The reference also spends one final feasibility row.
    # Without these three rows the budget admits the whole solve and denies the check.
    total = reference.counts.objective + reference.counts.constraints - 3
    result = sequential_linear_programming(
        problem_with(EvaluationBudget(total=total)), options=fresh_check, gradient_function=gradient
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert_allclose(result.point, reference.point, atol=0.0)
    assert result.objective_value == reference.objective_value
    assert result.n_iterations == reference.n_iterations
    assert result.final_constraints is not None
    # The final check reuses the observed residuals, so feasibility stays available.
    assert result.feasible is True
    assert result.counts.objective + result.counts.constraints == total


@pytest.mark.parametrize(
    "run",
    [
        lambda problem, inner: augmented_lagrangian(problem, inner_optimizer=inner),
        lambda problem, inner: penalty_barrier(problem, base_optimizer=inner),
    ],
    ids=["augmented_lagrangian", "penalty_barrier"],
)
def test_inner_budget_stop_is_not_outer_convergence_evidence(
    run: Callable[
        [OptimizationProblem, Callable[[OptimizationProblem], OptimizationResult]],
        ConstrainedOptimizationResult,
    ],
) -> None:
    """An inner solver that catches a budget denial does not let the outer method continue."""

    def inner(subproblem: OptimizationProblem) -> OptimizationResult:
        """Catch a denied 100-row batch, then return the start as a claimed convergence."""
        point = subproblem.initial_design[0]
        # Distinct designs keep the augmented Lagrangian observation memo from answering.
        with pytest.raises(EvaluationBudgetExceededError):
            subproblem.objective(point + np.linspace(0.0, 1e-3, 100).reshape(-1, 1))
        value = float(np.asarray(subproblem.objective(point.reshape(1, -1))).reshape(-1)[0])
        return OptimizationResult(
            problem=subproblem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [1.0],
        [-3.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 2.0),
        evaluation_budget=EvaluationBudget(total=50),
    )
    # The start x = 1 is optimal and feasible, so only the recorded denial stops the
    # outer method at its start.
    result = run(problem, inner)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert result.n_iterations == 0
    assert result.history == ()
    assert_allclose(result.point, [1.0], atol=0.0)
    assert result.objective_value == 0.0
    assert result.counts.subproblems == 1


def test_hard_budget_reuses_captured_final_feasibility() -> None:
    """A verified final design needs no new constraint row at the budget cap."""
    rows = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and return x**2."""
        rows["objective"] += len(points)
        return points[:, 0] ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows and return the residual x - 1."""
        rows["constraints"] += len(points)
        return points[:, 0] - 1.0

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Evaluate the constraints and the objective at the start, and return it as CONVERGED."""
        point = problem.initial_design[0]
        assert problem.constraints is not None
        assert problem.constraints.evaluate(point).feasible()[0]
        values = problem.objective(point.reshape(1, -1))
        assert isinstance(values, np.ndarray)
        value = float(values[0])
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
        )

    problem = OptimizationProblem.from_bounds(
        objective,
        [[0.5]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=2),
    )
    # The two-row budget admits the start objective and one constraint row only.
    result = solve(problem, solver)
    assert result.success
    assert result.feasible is True
    assert rows == {"objective": 1, "constraints": 1}
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]


def test_iterative_solver_families_retain_the_callback_iteration() -> None:
    """A stop callback ends each solver family at the design and record that it saw."""

    observed: list[IterationRecord] = []

    def stop_after_first(iteration: IterationRecord) -> bool:
        """Record the iteration and request termination."""
        observed.append(iteration)
        return True

    local = steepest_descent(
        _shifted_bowl(),
        options=LocalOptions(max_iterations=5, stop_callback=stop_after_first),
    )
    population = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=5,
            population_size=6,
            rng=default_rng(91),
            stop_callback=stop_after_first,
        ),
    )
    constrained = sequential_linear_programming(
        _active_boundary_problem(),
        options=SlpOptions(max_iterations=5, stop_callback=stop_after_first),
    )
    sampling = sampling_optimization(
        _shifted_bowl(),
        options=SamplingOptions(
            points=np.array([[-1.0, 1.0], [0.0, 0.0]]),
            batch_size=1,
            max_evaluations=2,
            stop_callback=stop_after_first,
        ),
    )
    bayesian_problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2,
        initial_design=np.array([[0.8]]),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
    )
    bayesian = bayesian_optimization(
        bayesian_problem,
        options=BayesianOptions(
            max_iterations=5,
            initial_evaluations=2,
            trial_batch_size=3,
            rng=default_rng(92),
            stop_callback=stop_after_first,
        ),
    )
    results = (local, population, constrained, sampling, bayesian)
    assert len(observed) == len(results)
    for result, callback_record in zip(results, observed, strict=True):
        assert result.status == OptimizationStatus.STOPPED
        assert not result.success
        assert result.n_iterations == 1
        retained = result.history[-1]
        assert retained.iteration == callback_record.iteration
        assert retained.objective_value == pytest.approx(callback_record.objective_value, abs=5e-8)
        assert_allclose(retained.point, callback_record.point, atol=1e-12)
        assert (retained.evaluation is None) == (callback_record.evaluation is None)
        assert_allclose(result.point, callback_record.point)
        assert result.objective_value == pytest.approx(callback_record.objective_value, abs=5e-8)


_BOWL = OptimizationProblem.from_bounds(
    lambda points: np.sum((points - 0.3) ** 2, axis=1), [0.9, 0.8], [0.0, 0.0], [1.0, 1.0]
)
_ROSENBROCK = OptimizationProblem.from_bounds(
    lambda points: 100 * (points[:, 1] - points[:, 0] ** 2) ** 2 + (1 - points[:, 0]) ** 2,
    [-1.2, 1.0],
    [-3.0, -3.0],
    [3.0, 3.0],
)


def _short_step(
    scalar: Callable[[FloatArray], float],
    point: FloatArray,
    direction: FloatArray,
    maximum: float,
    *,
    starting_value: float,
    directional_derivative: float,
    trial_gradient: Callable[[FloatArray], FloatArray],
    bounds: Bounds,
) -> LineSearchResult:
    """Accept a fixed step of at most 0.05, so steepest descent does not converge early."""
    return LineSearchResult(step_size=min(0.05, maximum), iterations=(), converged=True)


def _run_family(
    family: str, max_iterations: int, stride: int, stop: Callable[[IterationRecord], bool]
) -> OptimizationResult:
    """Run one solver family with its early convergence rule disabled.

    Parameters
    ----------
    family : str
        Function name of the solver, for example ``"trust_region"``.
    """
    if family == "steepest_descent":
        return steepest_descent(
            _BOWL,
            options=LocalOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                objective_tolerance=0.0,
                stop_callback=stop,
            ),
            line_search=_short_step,
        )
    if family == "trust_region":
        return trust_region(
            _ROSENBROCK,
            options=TrustRegionOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                gradient_tolerance=0.0,
                stop_callback=stop,
            ),
        )
    if family == "limited_memory_bfgs":
        return limited_memory_bfgs(
            _ROSENBROCK,
            options=LimitedMemoryBFGSOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                gradient_tolerance=0.0,
                stop_callback=stop,
            ),
        )
    if family == "nelder_mead":
        return nelder_mead(
            _BOWL,
            options=NelderMeadOptions(
                max_iterations=max_iterations, history_stride=stride, stop_callback=stop
            ),
        )
    if family == "covariance_matrix_adaptation":
        return covariance_matrix_adaptation(
            _BOWL,
            options=CovarianceMatrixAdaptationOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                point_tolerance=0.0,
                objective_tolerance=0.0,
                rng=default_rng(2),
                stop_callback=stop,
            ),
        )
    if family == "genetic_algorithm":
        return genetic_algorithm(
            _BOWL,
            options=GeneticAlgorithmOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                population_size=6,
                rng=default_rng(3),
                stop_callback=stop,
            ),
            convergence_function=lambda state: False,
        )
    return bayesian_optimization(
        _BOWL,
        options=BayesianOptions(
            max_iterations=max_iterations,
            history_stride=stride,
            initial_evaluations=2,
            trial_batch_size=2,
            allow_repeated_evaluations=True,
            rng=default_rng(4),
            stop_callback=stop,
        ),
    )


@pytest.mark.parametrize(
    "family",
    [
        "steepest_descent",
        "trust_region",
        "limited_memory_bfgs",
        "nelder_mead",
        "covariance_matrix_adaptation",
        "genetic_algorithm",
        "bayesian_optimization",
    ],
)
@pytest.mark.parametrize(
    ("count", "stride", "expected"),
    [(0, 3, []), (1, 3, [1]), (5, 3, [1, 3, 5]), (6, 3, [1, 3, 6]), (4, 9, [1, 4])],
)
def test_retained_history_keeps_stride_checkpoints_and_the_last_iteration(
    family: str, count: int, stride: int, expected: list[int]
) -> None:
    """Retained history keeps the first iteration, each stride multiple, and the last one."""
    observed: list[int] = []

    def stop_at_count(record: IterationRecord) -> bool:
        """Record every iteration and stop at ``count``."""
        observed.append(record.iteration)
        return record.iteration == count

    # The callback stops the run at count, before the limit; a zero limit runs nothing.
    result = _run_family(family, count + 3 if count else 0, stride, stop_at_count)
    assert observed == list(range(1, count + 1))
    assert result.n_iterations == count
    assert [record.iteration for record in result.history] == expected
    if count:
        assert result.status is OptimizationStatus.STOPPED
        assert_allclose(result.history[-1].point, result.point, atol=1e-12)
