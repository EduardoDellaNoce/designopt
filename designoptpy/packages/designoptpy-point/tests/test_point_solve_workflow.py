# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check solver selection and discovery, and the workflow options of solve.

The options are feasible-start recovery, best-feasible selection, refinement, logging, and back-off.
"""

from __future__ import annotations

import pickle
import re
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    ActiveSetOptions,
    AugmentedLagrangianOptions,
    BasinHoppingOptions,
    BasinHoppingResult,
    BayesianOptions,
    BobyqaOptions,
    CobylaOptions,
    CobyqaOptions,
    CovarianceMatrixAdaptationOptions,
    DecompositionEvolutionOptions,
    DividingRectanglesOptions,
    DividingRectanglesResult,
    DogboxOptions,
    EschOptions,
    FeasibleDirectionsOptions,
    FeasibleStartOptions,
    FilterSqpOptions,
    GaussNewtonOptions,
    GeneralizedReducedGradientOptions,
    GeneticAlgorithmOptions,
    GradientProjectionOptions,
    GradientProjectionResult,
    HypervolumeEvolutionOptions,
    ImplicitFilteringOptions,
    InteriorPointOptions,
    Interval,
    LeastSquaresProblem,
    LevenbergMarquardtOptions,
    LimitedMemoryBFGSOptions,
    LincoaOptions,
    LinearConstraints,
    LocalOptions,
    MmaOptions,
    MultiobjectiveBayesianOptions,
    MultiobjectiveOptimizationResult,
    MultistartOptions,
    MultistartResult,
    NelderMeadOptions,
    NewuoaOptions,
    NonlinearBranchAndBoundOptions,
    NonlinearBranchAndBoundResult,
    NonlinearConstraints,
    OptimizationProblem,
    OuterApproximationOptions,
    OuterApproximationResult,
    ParetoSearchOptions,
    ParticleSwarmOptions,
    PatternSearchOptions,
    PowellConjugateDirectionsOptions,
    QuasiNewtonOptions,
    RadialBasisOptions,
    RandomForestOptions,
    ReducedHessianSqpOptions,
    SamplingOptions,
    SequentialModelResult,
    SequentialOptimizationResult,
    SimplicialHomologyOptions,
    SimplicialHomologyResult,
    SimulatedAnnealingOptions,
    SimulatedAnnealingResult,
    SlpOptions,
    SpectralProjectedGradientOptions,
    SqpOptions,
    StogoOptions,
    StogoResult,
    StrengthParetoEvolutionOptions,
    SubplexOptions,
    TreeParzenEstimatorOptions,
    TruncatedNewtonOptions,
    TrustRegionOptions,
    TrustRegionReflectiveOptions,
    TrustRegionSqpOptions,
    UobyqaOptions,
    backed_off_bounds,
    describe_solver,
    gradient_projection,
    list_solvers,
    nonlinear_branch_and_bound,
    sampling_optimization,
    solve,
    spatial_branch_and_bound,
)
from designoptpy.point.adapters import ScipyDifferentialEvolutionOptions, ScipyMinimizeOptions
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.pattern_search import PatternSearchResult
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import (
    EvaluationCounts,
    GradientOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)
from designoptpy.point.workflow_dispatch import SolverSpec
from designoptpy.point.workflow_logging import ObjectiveLog


def _distance_to_point_two(points: FloatArray) -> FloatArray:
    """Return (x - 0.2)**2 per row; a module-level function lets results pickle."""
    return (points[:, 0] - 0.2) ** 2


def _at_least_point_four(points: FloatArray) -> FloatArray:
    """Return the residual 0.4 - x, so x >= 0.4 is feasible; module-level for pickle."""
    return 0.4 - points[:, :1]


def _outside_design_solver(problem: OptimizationProblem) -> OptimizationResult:
    """SolverSpec fixture: evaluate x = 0.5 and x = 3, then return x = 3."""
    points = np.array([[0.5], [3.0]])
    values = problem.objective(points)
    assert isinstance(values, np.ndarray)
    return OptimizationResult(
        problem=problem,
        point=points[1],
        objective_value=float(values[1]),
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[0],
        initial_objective_value=float(values[0]),
    )


def _upper_bound_solver(
    problem: OptimizationProblem, *, options: LocalOptions | None = None
) -> OptimizationResult:
    """SolverSpec refinement fixture: return the upper bound with status CONVERGED."""
    points = np.vstack((problem.initial_design[0], problem.bounds.upper))
    values = problem.objective(points)
    assert isinstance(values, np.ndarray)
    return OptimizationResult(
        problem=problem,
        point=points[1],
        objective_value=float(values[1]),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[0],
        initial_objective_value=float(values[0]),
    )


def _known_minimum_solver(problem: OptimizationProblem) -> OptimizationResult:
    """SolverSpec refinement fixture: return x = 0.2 as CONVERGED, without a check."""
    points = np.vstack((problem.initial_design[0], [0.2]))
    values = problem.objective(points)
    assert isinstance(values, np.ndarray)
    return OptimizationResult(
        problem=problem,
        point=points[1],
        objective_value=float(values[1]),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[0],
        initial_objective_value=float(values[0]),
    )


def _two_point_refinement_solver(problem: OptimizationProblem) -> OptimizationResult:
    """SolverSpec refinement fixture: evaluate x = 0.6 and 0.8, return 0.6."""
    # The last objective batch holds x = 0.8, so no matched observation of x = 0.6 exists.
    points = np.array([[0.6], [0.8]])
    values = problem.objective(points)
    assert isinstance(values, np.ndarray)
    return OptimizationResult(
        problem=problem,
        point=points[0],
        objective_value=float(values[0]),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[1],
        initial_objective_value=float(values[1]),
    )


def _nested_backoff_solver(problem: OptimizationProblem) -> OptimizationResult:
    """SolverSpec refinement fixture: a sampling solve that adds the back-off 0.02."""
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[1.0]])),
        refinement="sampling",
        refinement_options=SamplingOptions(points=np.array([[0.8]])),
        constraint_backoff=0.02,
        log_evaluations=True,
    )
    assert isinstance(result, OptimizationResult)
    return result


def _quasi_newton_pair(
    problem: OptimizationProblem, *, options: QuasiNewtonOptions | None = None
) -> OptimizationResult:
    """SolverSpec fixture: a quasi-Newton search refined by quasi-Newton."""
    result = solve(
        problem,
        "quasi-newton",
        options=options,
        refinement="quasi-newton",
        refinement_options=options,
    )
    assert isinstance(result, OptimizationResult)
    return result


@pytest.mark.parametrize(
    "solver,options",
    [
        ("trust-region", TrustRegionOptions()),
        ("limited-memory-bfgs", LimitedMemoryBFGSOptions()),
        ("truncated-newton", TruncatedNewtonOptions()),
        ("spectral-projected-gradient", SpectralProjectedGradientOptions()),
        ("feasible-directions", FeasibleDirectionsOptions()),
        ("interior-point", InteriorPointOptions()),
        ("filter-sqp", FilterSqpOptions()),
        ("generalized-reduced-gradient", GeneralizedReducedGradientOptions()),
        ("trust-region-sqp", TrustRegionSqpOptions()),
        ("reduced-hessian-sqp", ReducedHessianSqpOptions()),
        ("cobyqa", CobyqaOptions()),
        ("gradient-projection", GradientProjectionOptions()),
        ("powell-conjugate-directions", PowellConjugateDirectionsOptions()),
        ("cobyla", CobylaOptions()),
        ("bobyqa", BobyqaOptions(initial_radius=0.25)),
        ("implicit-filtering", ImplicitFilteringOptions()),
        ("subplex", SubplexOptions()),
        ("nelder-mead", NelderMeadOptions()),
        (
            "covariance-matrix-adaptation",
            CovarianceMatrixAdaptationOptions(rng=np.random.default_rng(35)),
        ),
    ],
)
def test_named_box_methods_find_known_minimum(
    solver: str,
    options: TrustRegionOptions
    | LimitedMemoryBFGSOptions
    | TruncatedNewtonOptions
    | SpectralProjectedGradientOptions
    | FeasibleDirectionsOptions
    | InteriorPointOptions
    | FilterSqpOptions
    | GeneralizedReducedGradientOptions
    | TrustRegionSqpOptions
    | ReducedHessianSqpOptions
    | CobyqaOptions
    | GradientProjectionOptions
    | PowellConjugateDirectionsOptions
    | CobylaOptions
    | BobyqaOptions
    | ImplicitFilteringOptions
    | SubplexOptions
    | NelderMeadOptions
    | CovarianceMatrixAdaptationOptions,
) -> None:
    """Each named box method, with its own options, finds the minimum 0.3 of (x - 0.3)**2."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.3) ** 2,
        initial_design=[0.9],
        lower=[0.0],
        upper=[1.0],
    )
    result = solve(problem, solver, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.success
    assert_allclose(result.point, [0.3], atol=2e-5)
    assert result.counts.objective_batches is not None


def test_lincoa_workflow_keeps_the_linear_boundary_witness() -> None:
    """A lower cost outside the linear constraint must not displace the feasible result."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 2.0) ** 2,
        [[0.0]],
        [-np.inf],
        [np.inf],
        linear_constraints=LinearConstraints(1, np.array([[1.0]]), np.array([0.5])),
    )
    result = solve(problem, "lincoa", options=LincoaOptions())
    assert isinstance(result, OptimizationResult)
    assert result.success and result.feasible
    assert_allclose(result.point, [0.5], atol=2e-5)
    assert result.counts.constraints == 0


@pytest.mark.parametrize(
    "solver,options",
    [("uobyqa", UobyqaOptions()), ("newuoa", NewuoaOptions())],
)
def test_unconstrained_interpolation_methods_use_unbounded_coordinates(
    solver: str, options: UobyqaOptions | NewuoaOptions
) -> None:
    """Named dispatch must preserve infinite bounds and the local solver's evidence."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 3.0) ** 2,
        initial_design=[0.0],
        lower=[-np.inf],
        upper=[np.inf],
    )
    result = solve(problem, solver, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.success
    assert_allclose(result.point, [3.0], atol=2e-5)
    assert result.counts.objective_batches is not None


@pytest.mark.parametrize(
    "solver, options",
    [
        (
            "simulated-annealing",
            SimulatedAnnealingOptions(
                rng=4,
                max_iterations=2,
                local_solver="nelder-mead",
                local_options=NelderMeadOptions(max_iterations=1),
            ),
        ),
        ("stogo", StogoOptions(rng=4, max_iterations=1, local_max_iterations=1)),
        (
            "basin-hopping",
            BasinHoppingOptions(
                rng=4,
                max_iterations=1,
                local_solver="nelder-mead",
                local_options=NelderMeadOptions(max_iterations=1),
            ),
        ),
        (
            "simplicial-homology",
            SimplicialHomologyOptions(
                max_iterations=1, local_options=NelderMeadOptions(max_iterations=1)
            ),
        ),
        (
            "multistart",
            MultistartOptions(
                rng=4,
                batch_size=2,
                max_iterations=1,
                local_options=NelderMeadOptions(max_iterations=1),
            ),
        ),
    ],
)
def test_logged_local_runs_restore_caller_callbacks(
    solver: str,
    options: SimulatedAnnealingOptions
    | BasinHoppingOptions
    | MultistartOptions
    | SimplicialHomologyOptions
    | StogoOptions,
) -> None:
    """Inspecting local endpoints after a logged run must not charge the finished search."""
    problem = OptimizationProblem.from_bounds(
        _distance_to_point_two,
        [0.8],
        [0.0],
        [1.0],
        evaluation_budget=EvaluationBudget(total=40),
    )
    result = solve(problem, solver, options=options, log_evaluations=True)
    assert isinstance(
        result,
        (
            SimulatedAnnealingResult,
            BasinHoppingResult,
            MultistartResult,
            SimplicialHomologyResult,
            StogoResult,
        ),
    )
    assert result.local_runs and not result.success
    for run in result.local_runs:
        local = run.result
        assert local.problem.objective is problem.objective
        assert_allclose(local.merit_function(local.point), [local.objective_value])


@pytest.mark.parametrize(
    "solver,options",
    [
        ("strength-pareto-evolution", StrengthParetoEvolutionOptions(population_size=6, rng=3)),
        ("hypervolume-evolution", HypervolumeEvolutionOptions(population_size=6, rng=3)),
        ("decomposition-evolution", DecompositionEvolutionOptions(population_size=6, rng=3)),
        ("multiobjective-bayesian", MultiobjectiveBayesianOptions(initial_evaluations=6, rng=3)),
    ],
)
def test_named_pareto_search_spends_only_the_initial_budget(
    solver: str,
    options: StrengthParetoEvolutionOptions
    | HypervolumeEvolutionOptions
    | DecompositionEvolutionOptions
    | MultiobjectiveBayesianOptions,
) -> None:
    """Pareto solvers retain a tradeoff archive when the initial batch uses the cap."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])),
        [0.5],
        [0.0],
        [1.0],
        evaluation_budget=EvaluationBudget(total=6),
    )
    result = solve(problem, solver, options=options, log_evaluations=True)
    assert isinstance(result, MultiobjectiveOptimizationResult)
    assert result.budget_exhausted and not result.success
    assert result.counts.objective == 6 and len(result.pareto_designs) == 6
    assert_allclose(result.pareto_objectives.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "solver,options",
    [
        ("radial-basis", RadialBasisOptions(rng=3)),
        ("tree-parzen", TreeParzenEstimatorOptions(rng=3)),
        ("random-forest", RandomForestOptions(rng=3)),
    ],
)
def test_sequential_models_keep_the_incumbent_witness_under_a_row_cap(
    solver: str,
    options: RadialBasisOptions | TreeParzenEstimatorOptions | RandomForestOptions,
) -> None:
    """A final constraint check must not consume the last row after a complete trial."""
    problem = OptimizationProblem.from_bounds(
        _distance_to_point_two,
        [0.8],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 0.5),
        evaluation_budget=EvaluationBudget(total=23),
    )
    result = solve(problem, solver, options=options, log_evaluations=True)
    assert isinstance(result, SequentialModelResult)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == result.counts.constraints == 11
    assert result.n_iterations == 1
    assert_allclose(result.final_constraints.inequality, [[result.point[0] - 0.5]])
    assert_allclose(result.observed_values.min(), result.objective_value)


@pytest.mark.parametrize("start", [0.2, 0.5])
def test_annealing_schedule_counts_start_checks_against_the_shared_limit(start: float) -> None:
    """An exact row stop must include the initial check and any feasibility recovery."""
    problem = OptimizationProblem.from_bounds(
        _distance_to_point_two,
        [start],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=_at_least_point_four),
        evaluation_budget=EvaluationBudget(1000),
    )
    options = SimulatedAnnealingOptions(cooling_rate=0.5, reanneal_ratio=0.4, block_size=1, rng=3)
    full = solve(
        problem, "simulated-annealing", options=options, feasible_start=FeasibleStartOptions()
    )
    assert full.status == OptimizationStatus.EVALUATIONS_COMPLETED
    limited = replace(
        problem, evaluation_budget=EvaluationBudget(full.counts.objective + full.counts.constraints)
    )
    tied = solve(
        limited, "simulated-annealing", options=options, feasible_start=FeasibleStartOptions()
    )
    assert tied.status == tied.solver_status == OptimizationStatus.MAX_EVALUATIONS
    assert tied.budget_exhausted and not tied.success
    assert isinstance(tied, OptimizationResult) and isinstance(full, OptimizationResult)
    assert_allclose(tied.point, full.point)


def _certified_spatial(problem: OptimizationProblem) -> OptimizationResult:
    """Supply the exact derivatives of a linear cost."""
    return spatial_branch_and_bound(
        problem,
        gradient_function=lambda scalar, x: np.ones(1),
        interval_hessians=lambda box: [[[Interval(0, 0)]]],
    )


def _nested_spatial(problem: OptimizationProblem) -> OptimizationResult:
    """Retain the certified results in both phases of a custom workflow."""
    solver = SolverSpec("bounded-linear", f"{__name__}._certified_spatial", None)
    result = solve(problem, solver, refinement=solver)
    assert isinstance(result, SequentialOptimizationResult) and result.success
    return result


@pytest.mark.parametrize("method", ["_certified_spatial", "_nested_spatial"])
def test_spatial_certificate_cannot_cover_a_larger_box(method: str) -> None:
    """The tightened minimum at 0.2 cannot bound the original minimum at zero."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1], [0], [2])
    spec = SolverSpec("bounded-linear", f"{__name__}.{method}", None)
    with pytest.raises(ValueError, match="constraint_backoff"):
        solve(problem, spec, constraint_backoff=0.1)


def _certified_mixed(problem: OptimizationProblem) -> OptimizationResult:
    """Qualify the initial assignment with exact linear derivatives."""
    return nonlinear_branch_and_bound(
        problem,
        options=NonlinearBranchAndBoundOptions(
            assume_convex=True, local_options=SqpOptions(max_iterations=0)
        ),
        gradient_function=lambda scalar, x: np.array([0.0, 1.0]),
        jacobian_function=lambda problem, x: (np.array([[0.0, -1.0]]), np.empty((0, 2))),
    )


def test_stricter_return_tolerance_invalidates_the_incumbent_gap() -> None:
    """The lower bound survives a stricter tolerance, but the incumbent no longer qualifies."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 1],
        [0, 0.375],
        [0, 0],
        [0, 1],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: 0.5 - x[:, 1], tolerance=0.125),
    )
    spec = SolverSpec("certified-mixed", f"{__name__}._certified_mixed", None, integers=True)
    original = solve(problem, spec)
    assert isinstance(original, NonlinearBranchAndBoundResult) and original.absolute_gap == 0
    strict = solve(problem, spec, return_constraint_tolerance=0.0)
    assert isinstance(strict, NonlinearBranchAndBoundResult)
    assert strict.feasible is False and not strict.success
    assert strict.lower_bound == original.lower_bound
    assert strict.absolute_gap is strict.relative_gap is strict.heuristic_gap is None


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        ("nonlinear-branch-and-bound", NonlinearBranchAndBoundOptions(max_iterations=1)),
        ("outer-approximation", OuterApproximationOptions(max_iterations=1)),
    ],
)
def test_affine_cancellation_cannot_qualify_the_cheaper_design(
    solver: str, options: NonlinearBranchAndBoundOptions | OuterApproximationOptions
) -> None:
    """The stricter tolerance rejects a unit violation lost in the dot product."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 1],
        [1, 0],
        [1, 0],
        [1, 1],
        integer_variables=[0],
        linear_constraints=LinearConstraints(
            2, np.array([[1e16, 1]]), np.array([1e16]), tolerance=2.0
        ),
    )
    strict = solve(problem, solver, options=options, return_constraint_tolerance=0.0)
    assert isinstance(strict, (NonlinearBranchAndBoundResult, OuterApproximationResult))
    assert strict.status is OptimizationStatus.INFEASIBLE
    assert strict.feasible is False and not strict.success
    assert strict.constraint_violation == 1.0
    assert strict.final_constraints is not None and strict.final_constraints.inequality[0, 0] == 1.0
    assert strict.heuristic_gap is None
    selected = solve(
        problem, solver, options=options, return_constraint_tolerance=0.0, return_best_feasible=True
    )
    assert isinstance(selected, OptimizationResult)
    assert selected.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    assert selected.feasible and selected.constraint_violation == 0.0
    assert_allclose(selected.point, [1, 0])


@pytest.mark.parametrize("budget", [None, EvaluationBudget(2)])
def test_combined_qualification_keeps_an_exact_affine_rejection(
    budget: EvaluationBudget | None,
) -> None:
    """Neither phase nor the workflow can erase a negative equality residual by cancellation."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 1],
        [1, 1],
        [1, 0],
        [1, 1],
        integer_variables=[0],
        linear_constraints=LinearConstraints(
            2, equality_matrix=np.array([[1e16, -1]]), equality_rhs=np.array([1e16]), tolerance=0.0
        ),
        evaluation_budget=budget,
    )
    result = solve(
        problem,
        "nonlinear-branch-and-bound",
        options=NonlinearBranchAndBoundOptions(max_iterations=0),
        refinement="outer-approximation",
        refinement_options=OuterApproximationOptions(max_iterations=0),
    )
    assert isinstance(result, SequentialOptimizationResult)
    for phase in (result.search_result, result.refinement_result, result):
        assert phase.feasible is False and phase.constraint_violation == 1.0
        assert phase.counts.constraints == 0


def test_global_gap_needs_the_requested_domain_and_a_feasible_design() -> None:
    """A smaller search box or a rejected incumbent cannot certify the original problem."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0],
        [0.0],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 0.49, tolerance=0.02),
    )
    options = DividingRectanglesOptions(lipschitz_constant=1.0, gap_tolerance=0.5)
    result = solve(problem, "dividing-rectangles", options=options, log_evaluations=True)
    assert isinstance(result, DividingRectanglesResult)
    assert result.success and result.gap == 0.5
    strict = solve(problem, "dividing-rectangles", options=options, return_constraint_tolerance=0.0)
    assert isinstance(strict, DividingRectanglesResult)
    assert strict.status is OptimizationStatus.INFEASIBLE
    assert not strict.success and strict.gap is None
    with pytest.raises(ValueError, match="constraint_backoff"):
        solve(problem, "dividing-rectangles", options=options, constraint_backoff=0.05)
    with pytest.raises(ValueError, match="constraint_backoff"):
        solve(
            problem,
            "sqp",
            refinement="dividing-rectangles",
            refinement_options=options,
            constraint_backoff=0.05,
        )


def test_augmented_lagrangian_dispatch_keeps_original_objective() -> None:
    """The augmented Lagrangian route reports the original objective, not the merit."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-3.0],
        upper=[3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )
    result = solve(problem, "augmented-lagrangian", options=AugmentedLagrangianOptions())
    assert result.success
    # The equality fixes x = 1, where the original objective (x - 2)**2 is 1.
    assert isinstance(result, OptimizationResult)
    assert_allclose(result.objective_value, 1.0, atol=3e-6)


@pytest.mark.parametrize(
    "solver,options",
    [
        ("gauss-newton", GaussNewtonOptions()),
        ("dogbox", DogboxOptions()),
        ("trust-region-reflective", TrustRegionReflectiveOptions()),
        ("levenberg_marquardt", LevenbergMarquardtOptions()),
    ],
)
def test_named_residual_methods_fit_inconsistent_data(
    solver: str,
    options: GaussNewtonOptions
    | LevenbergMarquardtOptions
    | DogboxOptions
    | TrustRegionReflectiveOptions,
) -> None:
    """Residual methods succeed at a least-squares optimum with nonzero cost."""
    # Residuals x - 1 and x - 3 cannot vanish together; their mean squared cost is 1 at x = 2.
    problem = LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
    )
    result = solve(problem, solver, options=options)
    assert result.success
    assert isinstance(result, OptimizationResult)
    assert_allclose(result.point, [2.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=1e-10)


def test_dispatch_rejects_incompatible_problem_and_option_families() -> None:
    """Dispatch rejects a problem or an options record of the wrong solver family."""
    residual_problem = LeastSquaresProblem(lambda points: points, np.array([1.0]))
    scalar_problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[1.0],
        lower=[-2.0],
        upper=[2.0],
    )
    with pytest.raises(TypeError, match="LeastSquaresProblem"):
        solve(scalar_problem, "gauss-newton")
    with pytest.raises(ValueError, match="LeastSquaresProblem"):
        solve(residual_problem, "trust-region")
    with pytest.raises(TypeError, match="GaussNewtonOptions"):
        solve(residual_problem, "gauss-newton", options=TrustRegionOptions())
    with pytest.raises(TypeError, match="TrustRegionOptions"):
        solve(scalar_problem, "trust-region", options=GaussNewtonOptions())


def test_dispatch_rejects_integer_local_solvers_and_runs_sampling() -> None:
    """Local solvers reject integer variables, and sampling projects its rows to integers."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([1.2]),
        np.array([0.0]),
        np.array([3.0]),
        integer_variables=np.array([0]),
    )
    with pytest.raises(ValueError, match="integer_variables"):
        solve(problem, "quasi-newton")
    result = solve(
        problem,
        "sampling",
        # Rows 0.2 and 1.8 project to 0 and 2; the square is smallest at 0.
        options=SamplingOptions(points=np.array([[0.2], [1.8]])),
    )
    assert isinstance(result, OptimizationResult)
    assert_allclose(result.point, np.array([0.0]))


def test_workflow_options_require_a_named_solver() -> None:
    """Workflow options fail for an anonymous callable solver and for residual solvers."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [[0.5]], [-1.0], [1.0])
    with pytest.raises(ValueError, match="workflow"):
        solve(problem, lambda current: solve(current), log_evaluations=True)
    residual = LeastSquaresProblem(residual=lambda x: x - 1.0, initial_design=np.array([0.0]))
    with pytest.raises(ValueError, match="workflow"):
        solve(residual, "gauss-newton", log_evaluations=True)


def test_solver_spec_loads_a_small_existing_adapter_with_capability_validation() -> None:
    """A SolverSpec loads its callable and rejects options other than its declared type."""
    spec = SolverSpec(
        "analytic-local",
        "designoptpy.point.adapters.scipy_minimize",
        "designoptpy.point.adapters.ScipyMinimizeOptions",
    )
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [[0.5]], [-1.0], [1.0]
    )
    result = solve(problem, spec, options=ScipyMinimizeOptions(scipy_options={"maxiter": 5}))
    assert result.success
    assert isinstance(result, OptimizationResult)
    np.testing.assert_allclose(result.point, [0.0], atol=1e-6)
    with pytest.raises(TypeError, match="ScipyMinimizeOptions"):
        solve(problem, spec, options=LocalOptions())


def test_solve_selects_the_scipy_method_and_seeds_differential_evolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Options reach SciPy: the selected method runs, and a seeded generator repeats a run."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2,
        [0.9, 0.9],
        [0.0, 0.0],
        [1.0, 1.0],
    )
    # Record the method that reaches the SciPy call boundary.
    import designoptpy.point.adapters as adapters

    requested: list[object] = []
    from scipy.optimize import minimize as scipy_call

    def recording_minimize(*arguments: object, **keywords: object) -> object:
        """Record the requested method, then call SciPy."""
        requested.append(keywords.get("method"))
        return scipy_call(*arguments, **keywords)

    monkeypatch.setattr(adapters, "minimize", recording_minimize)
    powell = solve(problem, "scipy-minimize", options=ScipyMinimizeOptions(method="Powell"))
    assert isinstance(powell, OptimizationResult)
    assert requested == ["Powell"]
    assert_allclose(powell.point, [0.3, 0.4], atol=1e-5)
    seeded = [
        solve(
            problem,
            "scipy-differential-evolution",
            options=ScipyDifferentialEvolutionOptions(
                rng=default_rng(5), scipy_options={"maxiter": 3, "popsize": 5}
            ),
        )
        for _ in range(2)
    ]
    first, second = seeded
    assert isinstance(first, OptimizationResult) and isinstance(second, OptimizationResult)
    np.testing.assert_array_equal(first.point, second.point)
    assert first.counts == second.counts


def test_solver_descriptions_drive_a_bounded_solve() -> None:
    """Frozen solver descriptions normalize names, load usable references, and filter by family."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [0.5], [0.0], [1.0]
    )
    description = describe_solver("Pattern_Search")
    assert description.name == "pattern-search"
    assert description.problem_family == "scalar"
    assert description.local
    assert not describe_solver("sampling").local
    with pytest.raises(ValueError, match="scalar"):
        replace(description, problem_family="multiobjective")
    with pytest.raises(TypeError, match="local"):
        replace(description, local=1)  # type: ignore[arg-type]
    assert description.options_type is not None
    function, options_type = description.load()
    assert callable(function)
    assert options_type is not None and issubclass(options_type, PatternSearchOptions)
    options = options_type(max_iterations=0)
    result = solve(problem, description, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.n_iterations == 0
    with pytest.raises(FrozenInstanceError):
        description.name = "changed"  # type: ignore[misc]
    scalar = list_solvers(problem_family="scalar")
    assert description.name in {item.name for item in scalar}
    assert all(item.problem_family == "scalar" for item in scalar)
    assert {"gauss-newton", "levenberg-marquardt"} <= {
        item.name for item in list_solvers(problem_family="residual")
    }


def test_solver_requests_reject_unknown_names_and_problem_families() -> None:
    """Unknown solver names and problem families fail before any solver runs."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [[0.5]], [-1.0], [1.0])
    with pytest.raises(ValueError, match="solver"):
        solve(problem, "missing-solver")
    with pytest.raises(ValueError, match="solver"):
        describe_solver("missing-solver")
    with pytest.raises(ValueError, match="problem_family"):
        list_solvers(problem_family="unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("factory", "keywords"),
    [
        (LocalOptions, {"max_iterations": 1.5}),
        (ActiveSetOptions, {"max_iterations": -1}),
        (ActiveSetOptions, {"lagrange_tolerance": 0.0}),
        (SlpOptions, {"move_limit_update": 1.0}),
        (SqpOptions, {"tolerance": np.inf}),
        (MmaOptions, {"move_limit_fraction": 1.0}),
        (BayesianOptions, {"kernel_length_scale": 0.0}),
        (ParticleSwarmOptions, {"velocity_bounds": np.array([[1.0], [-1.0]])}),
    ],
)
def test_solver_options_reject_invalid_iteration_and_tolerance_controls(
    factory: Callable[
        ...,
        LocalOptions
        | ActiveSetOptions
        | SlpOptions
        | SqpOptions
        | MmaOptions
        | BayesianOptions
        | ParticleSwarmOptions,
    ],
    keywords: dict[str, int | float | FloatArray],
) -> None:
    """Options records reject invalid iteration, tolerance, and population controls."""
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)


def test_custom_solver_reports_the_user_rows_it_caused() -> None:
    """A custom solver receives its options unchanged, and counts include its callback rows."""
    rows = {"objective": 0, "constraints": 0}
    received: list[dict[str, int]] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and return (x - 1)**2."""
        rows["objective"] += len(points)
        return (points[:, 0] - 1.0) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows and return the residual x - 0.8."""
        rows["constraints"] += len(points)
        return points[:, [0]] - 0.8

    def custom_solver(
        problem: OptimizationProblem, *, options: dict[str, int]
    ) -> OptimizationResult:
        """Record the options payload and sample x = 0 and x = 1."""
        received.append(options)
        return sampling_optimization(
            problem, options=SamplingOptions(points=np.array([[0.0], [1.0]]))
        )

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=inequality),
    )
    # Only x = 0 of the sweep meets x <= 0.8, so the result is x = 0 with objective 1.
    payload = {"limit": 3}
    result = solve(problem, custom_solver, options=payload)
    assert isinstance(result, OptimizationResult)
    assert received == [payload]
    assert_allclose(result.point, np.array([0.0]))
    assert result.objective_value == pytest.approx(1.0, abs=5e-8)
    # A completed explicit sweep is a budget stop: a usable feasible design, not a success.
    assert result.feasible and not result.success
    # The constraint rows hold the sweep and the final check.
    assert rows["objective"] == result.counts.objective >= 2
    assert rows["constraints"] == result.counts.constraints >= 2


def test_workflow_options_reach_each_named_solver() -> None:
    """Feasible-start and best-feasible options keep scalar minima and Pareto extremes."""

    scalar = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2,
        np.array([0.8]),
        np.array([0.0]),
        np.array([1.0]),
    )
    local = solve(
        scalar,
        "scipy-minimize",
        options=ScipyMinimizeOptions(scipy_options={"maxiter": 50}),
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    genetic = solve(
        replace(scalar, initial_design=np.array([[0.8], [0.2], [0.4], [0.6]])),
        "genetic-algorithm",
        options=GeneticAlgorithmOptions(
            max_iterations=0,
            population_size=4,
            rng=default_rng(70),
        ),
        feasible_start=FeasibleStartOptions(),
    )
    pattern = solve(
        scalar,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=50, mesh_tolerance=1e-5),
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    multi = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
        np.array([[0.0], [1.0]]),
        np.array([0.0]),
        np.array([1.0]),
    )
    pareto = solve(
        multi,
        "pareto-search",
        options=ParetoSearchOptions(
            max_iterations=1,
            population_size=4,
            rng=default_rng(71),
        ),
        feasible_start=FeasibleStartOptions(),
    )
    assert isinstance(pareto, MultiobjectiveOptimizationResult)
    for result in (local, genetic, pattern):
        assert isinstance(result, OptimizationResult)
        assert_allclose(result.point, [0.2], atol=2e-3, rtol=0.0)
        assert result.objective_value < 4e-6
    assert len(pareto.pareto_designs) > 0
    assert np.any(np.isclose(pareto.pareto_designs[:, 0], 0.0))
    assert np.any(np.isclose(pareto.pareto_designs[:, 0], 1.0))
    for first in pareto.pareto_objectives:
        assert not any(
            np.all(second <= first) and np.any(second < first)
            for second in pareto.pareto_objectives
        )


def test_feasible_start_moves_an_infeasible_start_before_the_solver() -> None:
    """Feasible-start recovery moves an infeasible start before the main solve."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 1.0) ** 2,
        [[0.9]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.8),
    )
    # The start 0.9 violates x <= 0.8; the constrained minimum of (x - 1)**2 is x = 0.8.
    plain = solve(problem, "scipy-minimize")
    recovered = solve(problem, "scipy-minimize", feasible_start=FeasibleStartOptions())
    assert isinstance(plain, OptimizationResult) and isinstance(recovered, OptimizationResult)
    assert plain.feasibility_result is None
    np.testing.assert_allclose(plain.initial_point, [0.9], atol=1e-12)
    assert recovered.feasibility_result is not None
    assert recovered.initial_point[0] <= 0.8 + 1e-6
    np.testing.assert_allclose(recovered.point, [0.8], atol=1e-6)


def test_recovery_weights_squared_equality_residuals() -> None:
    """The equality weight moves the recovery compromise, and a zero weight is rejected."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [[0.0]],
        [0.0],
        [3.0],
        constraints=NonlinearConstraints(
            combined=lambda x: (2.0 - x[:, :1], x[:, :1] - 1.0),
        ),
    )
    # 2 - x <= 0 and x - 1 = 0 conflict. Below x = 2, recovery minimizes
    # (2 - x) + w (x - 1)**2, whose minimum x = 1 + 1 / (2 w) is 1.25 for w = 2 and 1.5 for w = 1.
    for weight, expected in ((2.0, 1.25), (1.0, 1.5)):
        result = solve(
            problem,
            "sqp",
            feasible_start=FeasibleStartOptions(equality_residual_weight=weight),
        )
        assert isinstance(result, OptimizationResult)
        assert result.feasibility_result is not None
        assert result.feasibility_options is not None
        assert result.feasibility_options.equality_residual_weight == weight
        np.testing.assert_allclose(result.feasibility_result.point, [expected], atol=1e-4)
        np.testing.assert_allclose(result.initial_point, result.feasibility_result.point)
        # The retained recovery problem keeps the weight of its objective value.
        values = result.feasibility_result.problem.objective(
            result.feasibility_result.point.reshape(1, -1)
        )
        assert isinstance(values, np.ndarray)
        assert values[0] == pytest.approx(result.feasibility_result.objective_value, rel=1e-12)
    with pytest.raises(
        ValueError, match=r"^equality_residual_weight must be finite and positive\.$"
    ):
        # A zero weight would ignore the equality.
        FeasibleStartOptions(equality_residual_weight=0.0)


def test_recovery_without_stationarity_check_keeps_the_recovered_design() -> None:
    """Turning off the recovery stationarity check saves constraint rows and keeps every design."""
    problem = OptimizationProblem(
        lambda x: np.sum((x - 1.0) ** 2, axis=1),
        np.full((1, 3), 0.9),
        Bounds(np.zeros(3), np.full(3, 2.0)),
        NonlinearConstraints(inequality=lambda x: (np.sum(x, axis=1) - 1.5).reshape(-1, 1)),
    )
    # The start violates x0 + x1 + x2 <= 1.5, so recovery runs. Its stationarity check
    # estimates gradients that evaluate the constraints, and it runs after SciPy returns.
    checked = solve(problem, "scipy-minimize", feasible_start=FeasibleStartOptions())
    unchecked = solve(
        problem,
        "scipy-minimize",
        feasible_start=FeasibleStartOptions(stationarity=None),
    )
    assert isinstance(checked, OptimizationResult) and isinstance(unchecked, OptimizationResult)
    assert checked.feasibility_result is not None and unchecked.feasibility_result is not None
    assert unchecked.counts.constraints < checked.counts.constraints
    np.testing.assert_array_equal(
        unchecked.feasibility_result.point, checked.feasibility_result.point
    )
    np.testing.assert_array_equal(unchecked.point, checked.point)
    assert unchecked.status is checked.status


def test_seeded_integer_recovery_reuses_generator_and_retains_controls() -> None:
    """Equal seeds repeat integer recovery and the main search; results keep the controls."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 3.0) ** 2,
        [[0.0]],
        [0.0],
        [4.0],
        constraints=NonlinearConstraints(inequality=lambda points: 2.0 - points[:, 0]),
        integer_variables=np.array([0]),
    )
    results = [
        solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(
                rng=np.random.default_rng(12), population_size=8, max_iterations=2
            ),
            feasible_start=FeasibleStartOptions(
                integer_max_iterations=4, integer_population_size=3
            ),
        )
        for _ in range(2)
    ]
    first, second = results
    assert isinstance(first, OptimizationResult) and isinstance(second, OptimizationResult)
    np.testing.assert_allclose(first.point, second.point, atol=1e-12)
    assert first.counts == second.counts
    assert first.feasibility_result is not None
    assert first.feasibility_options is not None
    assert first.feasibility_options.integer_max_iterations == 4
    assert first.feasibility_options.rng is not None
    assert first.problem.constraints is not None
    assert first.problem.constraints.evaluate(first.point).feasible()[0]


def test_recovery_has_an_independent_hard_callback_budget() -> None:
    """Recovery stops at its own callback budget, and the main solver then runs without it."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: 1.0 - points[:, 0]),
    )
    result = solve(
        problem,
        "scipy-minimize",
        feasible_start=FeasibleStartOptions(evaluation_budget=EvaluationBudget(total=1)),
    )
    recovery = result.feasibility_result
    assert recovery is not None
    assert recovery.status is OptimizationStatus.MAX_EVALUATIONS
    assert recovery.counts.objective + recovery.counts.constraints == 1
    assert result.counts.objective > 1


@pytest.mark.parametrize(
    "solver,options",
    [
        ("simulated-annealing", SimulatedAnnealingOptions(max_evaluations=0)),
        ("basin-hopping", BasinHoppingOptions(max_evaluations=0)),
        ("multistart", MultistartOptions(max_evaluations=0)),
        ("simplicial-homology", SimplicialHomologyOptions(max_evaluations=0)),
        ("esch", EschOptions(max_evaluations=0)),
    ],
)
def test_best_feasible_selection_needs_an_observed_merit(
    solver: str,
    options: SimulatedAnnealingOptions
    | BasinHoppingOptions
    | MultistartOptions
    | SimplicialHomologyOptions
    | EschOptions,
) -> None:
    """An unevaluated start cannot replace a budget stop even if it satisfies every constraint."""
    problem = OptimizationProblem.from_bounds(
        _distance_to_point_two,
        [0.8],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 1),
    )
    result = solve(problem, solver, options=options, return_best_feasible=True)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and result.budget_exhausted
    assert result.counts.objective == result.counts.constraints == 0
    assert not result.success and result.feasible is None


def test_best_feasible_selection_replaces_an_infeasible_final_design() -> None:
    """Best-feasible selection returns the feasible start when the final design is infeasible."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 - 0.25),
    )
    # The default penalty constant is zero, so the merit -x ignores x**2 <= 0.25.
    # One step reaches the bound x = 1, which violates the constraint.
    one_step = LocalOptions(max_iterations=1)
    final = solve(problem, "steepest-descent", options=one_step)
    selected = solve(problem, "steepest-descent", options=one_step, return_best_feasible=True)
    assert isinstance(final, OptimizationResult) and isinstance(selected, OptimizationResult)
    assert not final.feasible
    np.testing.assert_allclose(selected.point, [0.0], atol=1e-12)
    assert selected.objective_value == pytest.approx(0.0, abs=1e-12)
    assert selected.feasible


@pytest.mark.parametrize(
    ("options", "solver_status"),
    [
        # The merit -x drives the solver to x = 1, which violates x**2 <= 0.25. One step stops
        # at the iteration limit. The default limit converges at x = 1 (zero projected gradient).
        (LocalOptions(max_iterations=1), OptimizationStatus.MAX_ITERATIONS),
        (LocalOptions(), OptimizationStatus.INFEASIBLE),
    ],
)
def test_best_feasible_selection_status_describes_the_returned_design(
    options: LocalOptions, solver_status: OptimizationStatus
) -> None:
    """A selected earlier design gets BEST_FEASIBLE_SELECTED; solver_status keeps the stop."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 - 0.25),
    )
    selected = solve(problem, "steepest-descent", options=options, return_best_feasible=True)
    assert isinstance(selected, OptimizationResult)
    assert selected.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    assert selected.solver_status is solver_status
    assert not selected.success
    assert selected.feasible
    np.testing.assert_allclose(selected.point, [0.0], atol=1e-12)


def test_best_feasible_selection_clears_the_final_gradient_norm() -> None:
    """A selected start does not inherit the gradient norm of the solver's final design."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 1.0),
    )
    # The merit (x - 2)**2 + 2 max(0, x - 1)**2 has its minimum at x = 4/3, which violates
    # x <= 1, so the workflow selects the start x = 0, which has no computed gradient norm.
    options = LocalOptions(evaluation=EvaluationOptions(penalty_constant=0.5))
    solver_result = solve(problem, "steepest-descent", options=options)
    assert isinstance(solver_result, GradientOptimizationResult)
    assert solver_result.projected_gradient_norm is not None
    selected = solve(problem, "steepest-descent", options=options, return_best_feasible=True)
    assert isinstance(selected, GradientOptimizationResult)
    assert selected.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    np.testing.assert_array_equal(selected.point, [0.0])
    assert selected.projected_gradient_norm is None


def _other_local_minimum(problem: OptimizationProblem) -> GradientProjectionResult:
    """Return a stationary left endpoint after a restart from the better right endpoint."""
    left = gradient_projection(replace(problem, initial_design=np.array([[-1.0]])))
    assert left.kkt is not None and left.stationarity_evidence is not None
    return replace(left, initial_point=np.array([2.0]), initial_objective_value=-4.0)


def test_best_feasible_selection_drops_checks_from_another_design() -> None:
    """A multiplier check at the lower bound says nothing about the upper bound."""
    problem = OptimizationProblem.from_bounds(lambda x: -(x[:, 0] ** 2), [2.0], [-1.0], [2.0])
    spec = SolverSpec("other-minimum", f"{__name__}._other_local_minimum", None)
    selected = solve(problem, spec, return_best_feasible=True)
    assert isinstance(selected, GradientProjectionResult)
    assert selected.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    assert selected.kkt is None and selected.stationarity_evidence is None


def test_best_feasible_selection_keeps_a_feasible_converged_result() -> None:
    """Best-feasible selection keeps CONVERGED when the final design is the feasible optimum."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [0.8], [0.0], [1.0]
    )
    result = solve(problem, "quasi-newton", return_best_feasible=True)
    assert isinstance(result, OptimizationResult)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.solver_status is OptimizationStatus.CONVERGED
    assert result.success
    np.testing.assert_allclose(result.point, [0.2], atol=1e-6)


def test_spec_without_options_type_calls_a_solver_without_an_options_parameter() -> None:
    """A SolverSpec without an options type calls its solver without the options keyword."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [[0.9]], [0.0], [1.0]
    )
    spec = SolverSpec("known-minimum", f"{__name__}._known_minimum_solver", None)
    # The direct, workflow, and refinement calls all reach the one-argument solver.
    direct = solve(problem, spec)
    workflow = solve(problem, spec, return_best_feasible=True)
    refined = solve(problem, spec, refinement=spec)
    for result in (direct, workflow, refined):
        assert isinstance(result, OptimizationResult)
        assert result.point[0] == pytest.approx(0.2, abs=0.0)


def test_best_feasible_selection_replaces_a_final_design_outside_the_bounds() -> None:
    """Selection treats an out-of-bounds final design as infeasible and returns an inside one."""

    # The fixture stands for any solver that returns a design outside the domain.
    # Workflow options apply only to named solvers, so a SolverSpec selects it.
    spec = SolverSpec("outside-design", f"{__name__}._outside_design_solver", None)
    problem = OptimizationProblem.from_bounds(lambda points: -points[:, 0], [[0.5]], [0.0], [1.0])
    result = solve(problem, spec, return_best_feasible=True)
    assert isinstance(result, OptimizationResult)
    np.testing.assert_allclose(result.point, [0.5], atol=0.0)
    assert result.objective_value == pytest.approx(-0.5, abs=0.0)
    assert result.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    assert result.feasible
    assert not result.success


def test_pattern_search_workflow_stops_at_the_linear_constraint() -> None:
    """The pattern-search workflow stops at the active linear constraint x <= 0.5."""

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.9) ** 2,
        np.array([0.1]),
        np.array([0.0]),
        np.array([1.0]),
        linear_constraints=LinearConstraints(1, np.array([[1.0]]), np.array([0.5])),
    )
    constrained = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=40, initial_mesh_size=0.25),
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(constrained, OptimizationResult)
    assert constrained.point[0] <= (0.5 + 1e-6)
    assert constrained.point[0] == pytest.approx(0.5, abs=2e-3)
    # (0.5 - 0.9)**2 = 0.16.
    assert constrained.objective_value == pytest.approx(0.16, abs=2e-3)


def test_refinement_requires_a_scalar_solver_and_its_own_name() -> None:
    """Refinement needs a named scalar solver, and refinement options need a refinement."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [[0.5]], [-1.0], [1.0])
    with pytest.raises(ValueError, match="refinement"):
        solve(problem, "pattern-search", refinement="pareto-search")
    with pytest.raises(TypeError, match="refinement"):
        solve(problem, "pattern-search", refinement=solve)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="refinement_options"):
        solve(problem, "pattern-search", refinement_options=ScipyMinimizeOptions())
    with pytest.raises(ValueError, match="refinement"):
        solve(
            OptimizationProblem.from_bounds(
                lambda x: np.column_stack((x[:, 0] ** 2, (1.0 - x[:, 0]) ** 2)),
                [[0.5]],
                [0.0],
                [1.0],
            ),
            "pareto-search",
            options=ParetoSearchOptions(max_iterations=0, population_size=2),
            refinement="scipy-minimize",
        )


def test_repaired_sequential_initial_point_and_value_form_one_coherent_record() -> None:
    """After recovery, the sequential initial point and initial objective match."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [[0.0]],
        [0.0],
        [2.0],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 1.0),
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


def test_feasible_start_logging_and_refinement_retain_each_phase() -> None:
    """Recovery, logging, and refinement keep each phase result and a continuous start."""

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.25) ** 2,
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        linear_constraints=LinearConstraints(1, np.array([[1.0]]), np.array([0.8])),
    )
    local = solve(
        problem,
        "scipy-minimize",
        options=ScipyMinimizeOptions(scipy_options={"maxiter": 50}),
        log_evaluations=True,
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(local, OptimizationResult)
    assert isinstance(local.objective_log, ObjectiveLog)
    assert local.feasibility_result is not None
    assert local.point[0] <= (0.8 + 1e-6)
    assert local.initial_point[0] <= (0.8 + 1e-6)
    assert local.problem.bounds.contains(local.initial_point)[0]
    assert len(local.objective_log.samples) > 0

    constrained = OptimizationProblem.from_bounds(
        problem.objective,
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
    )
    combined = solve(
        constrained,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=4),
        refinement="scipy-minimize",
        refinement_options=ScipyMinimizeOptions(scipy_options={"maxiter": 50}),
        log_evaluations=True,
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(combined, SequentialOptimizationResult)
    assert combined.objective_log is not None
    assert np.isfinite(combined.search_result.objective_value)
    assert np.isfinite(combined.refinement_result.objective_value)
    assert combined.objective_value == pytest.approx(0.0, abs=5e-7)
    assert_allclose(
        combined.refinement_result.initial_point, combined.search_result.point, atol=1e-6
    )
    assert combined.refinement_result.objective_value <= (
        combined.search_result.objective_value + 1e-6
    )


def test_refinement_merit_matches_its_objective_value() -> None:
    """The merit of a refinement result uses the scalarizer of the refinement phase."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1.0) ** 2)),
        [[0.8]],
        [-2.0],
        [2.0],
    )
    # 10 x**2 + (x - 1)**2 has its minimum 10/11 at x = 1/11. The default sum gives 101/121
    # there, so a merit that fell back to the default would disagree with objective_value.
    evaluation = EvaluationOptions(scalarizer=lambda values: 10.0 * values[:, 0] + values[:, 1])
    result = solve(
        problem,
        "nelder-mead",
        options=NelderMeadOptions(evaluation=evaluation),
        refinement="quasi-newton",
        refinement_options=QuasiNewtonOptions(evaluation=evaluation),
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.merit_function(result.point)[0] == pytest.approx(
        result.objective_value, abs=1e-15
    )
    assert result.objective_value == pytest.approx(10.0 / 11.0, abs=1e-8)


def test_retained_workflow_results_use_caller_callbacks_after_the_budget_is_used() -> None:
    """Retained phase results call the caller's model after the budget is spent, and pickle."""

    def problem_with(budget: EvaluationBudget | None) -> OptimizationProblem:
        """Return min (x - 0.2)**2 subject to x >= 0.4 on [0, 1], started at x = 0.1."""
        return OptimizationProblem.from_bounds(
            _distance_to_point_two,
            [[0.1]],
            [0.0],
            [1.0],
            constraints=NonlinearConstraints(inequality=_at_least_point_four),
            evaluation_budget=budget,
        )

    unbudgeted = solve(
        problem_with(None),
        "scipy-minimize",
        refinement="scipy-minimize",
        feasible_start=FeasibleStartOptions(),
    )
    rows = unbudgeted.counts.objective
    # The second run gets exactly the rows of the first, so it spends its whole budget.
    total_rows = rows + unbudgeted.counts.constraints
    result = solve(
        problem_with(EvaluationBudget(total=total_rows)),
        "scipy-minimize",
        refinement="scipy-minimize",
        feasible_start=FeasibleStartOptions(),
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.counts.objective == rows
    refinement = result.refinement_result
    for _ in range(2):
        assert refinement.merit_function(refinement.point)[0] == pytest.approx(
            refinement.objective_value, rel=1e-15
        )
    restored = pickle.loads(pickle.dumps(result))
    assert isinstance(restored, SequentialOptimizationResult)
    recovery = restored.search_result.feasibility_result
    assert recovery is not None
    # The violation of x >= 0.4 at the start x = 0.1 is 0.4 - 0.1 = 0.3.
    assert recovery.merit_function([0.1])[0] == pytest.approx(0.3, abs=1e-12)
    assert restored.refinement_result.merit_function(restored.point)[0] == pytest.approx(
        restored.objective_value, rel=1e-15
    )


def test_nested_workflow_phases_use_caller_callbacks() -> None:
    """Phases nested in a custom solver's result call the caller's model and pickle."""
    spec = SolverSpec(
        "quasi-newton-pair",
        f"{__name__}._quasi_newton_pair",
        "designoptpy.point.options.QuasiNewtonOptions",
    )
    problem = OptimizationProblem.from_bounds(_distance_to_point_two, [[0.9]], [0.0], [1.0])
    # A nested phase that kept a counted callback, a local function, would make pickle fail.
    settings = QuasiNewtonOptions(max_iterations=2)
    result = solve(
        problem, spec, options=settings, refinement="quasi-newton", refinement_options=settings
    )
    restored = pickle.loads(pickle.dumps(result))
    assert isinstance(restored, SequentialOptimizationResult)
    nested = restored.search_result
    assert isinstance(nested, SequentialOptimizationResult)
    for phase in (nested.search_result, nested.refinement_result):
        assert phase.merit_function(phase.point)[0] == pytest.approx(
            phase.objective_value, rel=1e-15
        )


def test_sequential_history_uses_completed_search_work_after_retention_cap() -> None:
    """Refinement history iterations follow all search iterations, also with a history cap."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.37) ** 2, [0.9], [0.0], [1.0]
    )
    result = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=4, history_limit=1),
        refinement="scipy-minimize",
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.search_result.n_iterations > len(result.search_result.history)
    assert result.refinement_result.history
    combined = result.history[len(result.search_result.history) :]
    for joined, local in zip(combined, result.refinement_result.history, strict=True):
        assert joined.iteration - local.iteration == result.search_result.n_iterations
        np.testing.assert_allclose(joined.point, local.point, atol=1e-12)
    assert np.all(np.diff([item.iteration for item in result.history]) > 0)
    np.testing.assert_allclose(result.point, [0.37], atol=1e-5)


def test_refinement_caps_combined_logs_without_losing_evaluated_rows() -> None:
    """A combined log cap keeps the last refinement call, and the row totals stay complete."""
    objective_rows = 0
    constraint_rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and return (x - 0.4)**2."""
        nonlocal objective_rows
        objective_rows += len(points)
        return (points[:, 0] - 0.4) ** 2

    def constraint(points: FloatArray) -> FloatArray:
        """Count rows and return the always satisfied residual -1."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    problem = OptimizationProblem.from_bounds(
        objective, [[0.8]], [0.0], [1.0], constraints=NonlinearConstraints(inequality=constraint)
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
    # The cap keeps the latest call, which belongs to the refinement phase.
    # The combined row count is the sum of both phase counts.
    for combined, search, refinement in (
        (
            result.objective_log,
            result.search_result.objective_log,
            result.refinement_result.objective_log,
        ),
        (
            result.constraint_log,
            result.search_result.constraint_log,
            result.refinement_result.constraint_log,
        ),
    ):
        assert search is not None and refinement is not None
        np.testing.assert_allclose(combined.inputs[-1], refinement.inputs[-1], atol=0.0)
        assert search.number_of_evaluations is not None
        assert refinement.number_of_evaluations is not None
        assert combined.number_of_evaluations == (
            search.number_of_evaluations + refinement.number_of_evaluations
        )


def test_logged_problem_keeps_one_residual_per_linear_constraint() -> None:
    """Logging keeps one residual per linear constraint in the returned problem."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 2.0) ** 2,
        [[1.0]],
        [0.0],
        [2.0],
        linear_constraints=LinearConstraints(1, np.array([[1.0]]), np.array([1.5])),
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


@pytest.mark.parametrize("solver", ["scipy-minimize", "pattern-search"])
@pytest.mark.parametrize("return_best_feasible", [False, True])
def test_evaluation_logging_leaves_returned_design_and_counts_unchanged(
    solver: str, return_best_feasible: bool
) -> None:
    """Evaluation logging leaves the returned design, objective value, and counts unchanged."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] ** 2 - 0.25),
    )
    plain = solve(problem, solver, return_best_feasible=return_best_feasible)
    logged = solve(problem, solver, return_best_feasible=return_best_feasible, log_evaluations=True)
    assert isinstance(plain, OptimizationResult) and isinstance(logged, OptimizationResult)
    assert logged.objective_log is not None and logged.constraint_log is not None
    # Logging wraps the callbacks without new arithmetic, so 1e-15 relative covers the results.
    np.testing.assert_allclose(logged.point, plain.point, rtol=1e-15, atol=0.0)
    assert logged.objective_value == pytest.approx(plain.objective_value, rel=1e-15, abs=0.0)
    assert logged.counts.objective == plain.counts.objective
    assert logged.counts.constraints == plain.counts.constraints
    assert logged.counts.objective_batches == plain.counts.objective_batches
    assert logged.counts.constraint_batches == plain.counts.constraint_batches


def test_logging_counts_each_call_of_separate_constraint_callbacks() -> None:
    """Logging keeps separate constraint callbacks separate and counts the rows of each."""
    received = {"objective": 0, "inequality": 0, "equality": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and return the squared distance to (0.3, 0.4)."""
        received["objective"] += len(points)
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows and return x + y - 0.6, which is feasible when nonpositive."""
        received["inequality"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6

    def equality(points: FloatArray) -> FloatArray:
        """Count rows and return x - 0.3, which is feasible when zero."""
        received["equality"] += len(points)
        return points[:, :1] - 0.3

    problem = OptimizationProblem.from_bounds(
        objective,
        [[0.9, 0.9]],
        [0.0, 0.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=inequality, equality=equality),
    )
    # SLSQP requests the inequality and the equality group in separate calls.
    counts: dict[bool, tuple[int, int, int | None, int | None]] = {}
    for log_evaluations in (False, True):
        received.update(objective=0, inequality=0, equality=0)
        result = solve(problem, "scipy-minimize", log_evaluations=log_evaluations)
        assert isinstance(result, OptimizationResult)
        assert result.counts.objective == received["objective"]
        assert result.counts.constraints == received["inequality"] + received["equality"]
        counts[log_evaluations] = (
            result.counts.objective,
            result.counts.constraints,
            result.counts.objective_batches,
            result.counts.constraint_batches,
        )
    assert counts[True] == counts[False]
    log = result.constraint_log
    assert log is not None
    assert log.number_of_evaluations == result.counts.constraints
    assert log.inequality.shape == (received["inequality"], 1)
    assert log.equality.shape == (received["equality"], 1)
    np.testing.assert_allclose(log.equality, log.equality_samples[:, :1] - 0.3, atol=0.0)


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_skips_absent_start_and_checks_restrictions(
    multiobjective: bool,
) -> None:
    """Without a start, generated designs meet bounds, integer coordinates, and all constraints."""

    def objective(points: FloatArray) -> FloatArray:
        """Return x0**2 + x1**2, or the columns x0**2 and (1 - x0)**2; fail on an empty batch."""
        assert len(points) > 0, "an absent initial design must not reach the objective"
        if multiobjective:
            return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))
        return np.sum(points**2, axis=1)

    def inequality(points: FloatArray) -> FloatArray:
        """Return the satisfied residual x0 - 1; fail on an empty batch."""
        assert len(points) > 0, "an absent initial design must not reach the constraint"
        return points[:, :1] - 1.0

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 2)),
        [0.0, 0.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        linear_constraints=LinearConstraints(2, np.array([[1.0, 1.0]]), np.array([2.0])),
        integer_variables=[1],
    )
    generator = np.random.default_rng(21)
    if multiobjective:
        result = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        selected = result.pareto_designs
        assert selected.shape[0] > 0
        assert result.initial_feasible_design.shape == (0, 2)
        assert result.constraint_violation_feasible is None
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, OptimizationResult)
        selected = result.point.reshape(1, -1)
        assert np.isfinite(result.objective_value)
    assert result.feasibility_result is None
    assert result.feasible
    assert np.all(problem.domain_contains(selected))
    assert np.all(result.problem.evaluate_constraints(selected).feasible())


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_does_not_invent_feasibility(multiobjective: bool) -> None:
    """A generated population does not make an always-violated constraint feasible."""

    def objective(points: FloatArray) -> FloatArray:
        """Return x**2, or the columns x and 1 - x when multiobjective."""
        if multiobjective:
            return np.column_stack((points[:, 0], 1.0 - points[:, 0]))
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 1)),
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.full((len(points), 1), 0.5)),
    )
    generator = np.random.default_rng(22)
    if multiobjective:
        result = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        assert result.pareto_designs.shape == (0, 1)
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
    assert not result.feasible
    assert not result.success
    assert result.feasibility_result is None


def test_final_check_rejects_a_fractional_returned_integer_design() -> None:
    """The final check rejects a fractional integer design despite a convergence claim."""

    def fractional_solver(problem: OptimizationProblem) -> OptimizationResult:
        """Return x = 0.5 with a convergence claim that ignores the integer restriction."""
        point = np.array([0.5])
        values = problem.objective(point.reshape(1, -1))
        assert isinstance(values, np.ndarray)
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=float(values[0]),
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="Backend claimed convergence.",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        [0.0],
        [2.0],
        integer_variables=[0],
    )
    result = solve(problem, fractional_solver)
    assert not result.feasible
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE
    assert isinstance(result, OptimizationResult)
    assert result.point[0] == pytest.approx(0.5, abs=1e-12)


def test_refinement_workflow_keeps_a_better_search_design() -> None:
    """A costlier or infeasible refinement does not replace a better qualified search design."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [[0.9]], [0.0], [1.0]
    )
    # The search reaches x = 0.2. The refinements end at the bound x = 1 (objective 0.64)
    # and at x = 3, outside the bounds.
    for fixture in ("_upper_bound_solver", "_outside_design_solver"):
        spec = SolverSpec(fixture, f"{__name__}.{fixture}", None)
        result = solve(problem, "pattern-search", refinement=spec)
        assert isinstance(result, SequentialOptimizationResult)
        assert result.returned_phase == "search"
        assert_allclose(result.point, result.search_result.point, atol=0.0)
        assert result.point[0] == pytest.approx(0.2, abs=1e-5)
        assert result.objective_value == result.search_result.objective_value
        assert result.status is result.search_result.status
        assert result.success is result.search_result.success
        assert result.feasible
    # The fixture records no merit policy, so the workflow records the policy of its options
    # and compares the costs on the same merit scale 2 * f.
    doubled = EvaluationOptions(scalarizer=lambda values: 2.0 * values[:, 0])
    upper = SolverSpec(
        "_upper_bound_solver",
        f"{__name__}._upper_bound_solver",
        "designoptpy.point.options.LocalOptions",
    )
    for feasible_start in (None, FeasibleStartOptions()):
        weighted = solve(
            problem,
            "nelder-mead",
            options=NelderMeadOptions(evaluation=doubled),
            refinement=upper,
            refinement_options=LocalOptions(evaluation=doubled),
            feasible_start=feasible_start,
        )
        assert isinstance(weighted, SequentialOptimizationResult)
        assert weighted.returned_phase == "search"
        assert weighted.point[0] == pytest.approx(0.2, abs=1e-3)
        assert weighted.refinement_result.evaluation_options is doubled


def test_refinement_workflow_returns_a_qualified_refinement_that_costs_no_more() -> None:
    """A qualified refinement that costs no more than the search design is returned."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [[0.9]], [0.0], [1.0]
    )
    # Two pattern-search iterations stop away from x = 0.2. The custom refinement leaves
    # the final check to the workflow (feasible None).
    custom = SolverSpec("_known_minimum_solver", f"{__name__}._known_minimum_solver", None)
    for refinement in ("scipy-minimize", custom):
        result = solve(
            problem,
            "pattern-search",
            options=PatternSearchOptions(max_iterations=2),
            refinement=refinement,
        )
        assert isinstance(result, SequentialOptimizationResult)
        assert result.search_result.objective_value > 1e-4
        assert result.returned_phase == "refinement"
        assert_allclose(result.point, result.refinement_result.point, atol=0.0)
        assert result.point[0] == pytest.approx(0.2, abs=1e-5)
        assert result.feasible


@pytest.mark.parametrize("solver", ["quasi-newton", "steepest-descent"])
def test_best_feasible_selection_reuses_the_residuals_of_gradient_records(solver: str) -> None:
    """Selection reuses gradient-record residuals and selects the same design without reuse."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - 1.0) ** 2, axis=1),
        [[-0.5, 0.2]],
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, 0] + points[:, 1] - 1.5
        ),
    )
    reused, fresh = (
        solve(problem, solver, return_best_feasible=True, reuse_history_residuals=reuse)
        for reuse in (True, False)
    )
    assert isinstance(reused, OptimizationResult) and isinstance(fresh, OptimizationResult)
    assert reused.history
    assert reused.status is fresh.status
    np.testing.assert_array_equal(reused.point, fresh.point)
    assert reused.objective_value == fresh.objective_value
    assert reused.feasible is fresh.feasible
    # The constraint is deterministic, and the final design equals the last record point,
    # so the reuse saves one row per retained record plus one for the final design.
    assert fresh.counts.constraints - reused.counts.constraints == len(reused.history) + 1
    with pytest.raises(TypeError, match="reuse_history_residuals"):
        solve(problem, solver, reuse_history_residuals=1)  # type: ignore[arg-type]


def _half_bound_problem(upper: float = 1.0) -> OptimizationProblem:
    """Return min x subject to 0.5 - x <= 0 (tolerance 1e-6) on [0, upper], started at upper."""
    return OptimizationProblem.from_bounds(
        lambda points: points[:, 0],
        [[upper]],
        [0.0],
        [upper],
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, :1]),
    )


def test_return_constraint_tolerance_judges_the_returned_design() -> None:
    """A returned-design tolerance of zero rejects a design that the source tolerance accepts."""
    problem = _half_bound_problem()
    # The cheaper 0.4999995 has residual 5e-7, within the source tolerance 1e-6.
    options = SamplingOptions(points=np.array([[0.4999995], [0.6]]))
    default = solve(problem, "sampling", options=options)
    exact = solve(problem, "sampling", options=options, return_constraint_tolerance=0.0)
    assert isinstance(default, OptimizationResult) and isinstance(exact, OptimizationResult)
    assert_allclose(default.point, [0.4999995], atol=0.0)
    assert default.feasible is True
    assert_allclose(exact.point, [0.4999995], atol=0.0)
    assert exact.feasible is False
    assert exact.success is False
    # An exhausted sweep is not a converged status, so the status stays.
    assert exact.status is default.status


def test_return_constraint_tolerance_selects_the_phase_with_one_rule() -> None:
    """One returned-design tolerance judges both phases, so the exact search design wins."""
    problem = _half_bound_problem()
    # Residuals: 0 for the search 0.5, 5e-7 for the refinement 0.4999995. Both pass the
    # source tolerance 1e-6; only the search passes the tolerance 0.
    search = SamplingOptions(points=np.array([[0.5]]))
    refinement = SamplingOptions(points=np.array([[0.4999995]]))
    default = solve(
        problem, "sampling", options=search, refinement="sampling", refinement_options=refinement
    )
    exact = solve(
        problem,
        "sampling",
        options=search,
        refinement="sampling",
        refinement_options=refinement,
        return_constraint_tolerance=0.0,
    )
    assert isinstance(default, SequentialOptimizationResult)
    assert isinstance(exact, SequentialOptimizationResult)
    assert default.returned_phase == "refinement"
    assert exact.returned_phase == "search"
    assert_allclose(exact.point, [0.5], atol=0.0)
    assert exact.feasible is True
    assert exact.refinement_result.feasible is False


def test_return_constraint_tolerance_must_not_exceed_the_source_tolerance() -> None:
    """A negative, too large, or Pareto returned-design tolerance fails before any callback."""
    problem = _half_bound_problem()
    with pytest.raises(
        ValueError,
        match=r"^return_constraint_tolerance must not exceed the constraint tolerance of the "
        r"problem\.$",
    ):
        solve(problem, "sampling", return_constraint_tolerance=1e-3)
    with pytest.raises(
        ValueError, match=r"^return_constraint_tolerance must be finite and nonnegative\.$"
    ):
        solve(problem, "sampling", return_constraint_tolerance=-1.0)
    with pytest.raises(
        ValueError, match=r"^return_constraint_tolerance applies only to scalar solvers\.$"
    ):
        solve(problem, "pareto-search", return_constraint_tolerance=0.0)


@pytest.mark.parametrize(
    # Exact float64 results from the reference vector G113-backed-off-bounds.json.
    # 1: width 10 moves by 0.1 * 10 = 1, one-sided bounds by 0.1; the fixed bound stays.
    # 2: d >= 1/2 collapses to midpoints; the narrow coordinate gives s_min = 0.0005.
    # 3: the narrow coordinate moves by 0.002 * 0.01 = 2e-5 = s_min. 4: zero back-off copies.
    # 5: 0.25 * 1e308 - 0.25 * (-1e308) = 5e307 stays finite; the width would overflow.
    ("lower", "upper", "backoff", "expected_lower", "expected_upper", "expected_smallest"),
    [
        (
            [0.0, -np.inf, 1.0, -2.0],
            [10.0, 5.0, 1.0, np.inf],
            0.1,
            [1.0, -np.inf, 1.0, -1.9],
            [9.0, 4.9, 1.0, np.inf],
            0.1,
        ),
        ([0.0, 0.0], [1.0, 0.001], 0.6, [0.5, 0.0005], [0.5, 0.0005], 0.0005),
        ([0.0, 0.0], [0.01, 100.0], 0.002, [2e-05, 0.2], [0.009980000000000001, 99.8], 2e-05),
        ([-1.0], [1.0], 0.0, [-1.0], [1.0], 0.0),
        ([-1e308], [1e308], 0.25, [-5e307], [5e307], 0.25),
    ],
)
def test_backed_off_bounds_follow_the_width_rule(
    lower: list[float],
    upper: list[float],
    backoff: float,
    expected_lower: list[float],
    expected_upper: list[float],
    expected_smallest: float,
) -> None:
    """Bounds move inward by a width-relative or absolute back-off, without crossing or overflow."""
    tightened_lower, tightened_upper, smallest = backed_off_bounds(lower, upper, backoff)
    assert tightened_lower.tolist() == expected_lower
    assert tightened_upper.tolist() == expected_upper
    assert smallest == expected_smallest


def test_constraint_backoff_returns_a_design_inside_the_original_constraints() -> None:
    """A back-off returns a design with a margin inside the original constraint."""
    problem = _half_bound_problem(upper=2.0)
    # Back-off 1e-3 tightens the constraint to x >= 0.501 and the bounds to [0.002, 1.998].
    # s_min = 1e-3 gives the tolerance 1e-4, so SQP ends within 1e-4 of 0.501.
    problem = replace(problem, initial_design=np.array([[1.5]]))
    result = solve(
        problem,
        "sqp",
        constraint_backoff=1e-3,
        return_constraint_tolerance=0.0,
        log_evaluations=True,
    )
    assert isinstance(result, OptimizationResult)
    assert 0.5009 <= result.point[0] <= 0.5011
    assert result.feasible is True
    assert result.constraint_violation == 0.0
    assert result.constraint_log is not None
    # The logs hold the original residuals 0.5 - x, negative at the tightened designs.
    assert np.max(result.constraint_log.inequality) < 0.0
    assert result.problem is problem


def test_constraint_backoff_rejects_invalid_requests() -> None:
    """Invalid back-off requests fail before any callback call."""
    calls = {"count": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count the call and return the first coordinate."""
        calls["count"] += 1
        return points[:, 0]

    problem = OptimizationProblem.from_bounds(objective, [[1.0]], [0.0], [2.0])
    integer = replace(problem, integer_variables=np.array([0]))
    # A back-off of an integer coordinate would move it off the integer lattice,
    # and a Pareto archive has no single returned design to qualify.
    requests: list[tuple[Callable[[], object], str]] = [
        (
            lambda: solve(problem, "sqp", constraint_backoff=-1e-3),
            "constraint_backoff must be finite and nonnegative.",
        ),
        (
            lambda: solve(problem, "sqp", backoff_tolerance=1e-4),
            "backoff_tolerance requires constraint_backoff > 0.",
        ),
        (
            lambda: solve(problem, "pareto-search", constraint_backoff=1e-3),
            "constraint_backoff applies only to scalar solvers.",
        ),
        (
            lambda: solve(integer, "differential-evolution", constraint_backoff=1e-3),
            "constraint_backoff requires a problem without integer_variables.",
        ),
    ]
    for request, message in requests:
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            request()
    assert calls["count"] == 0


def test_tightened_refinement_phase_keeps_its_tightened_problem() -> None:
    """Only the refinement phase is tightened, and its retained problem stays tightened."""
    problem = _half_bound_problem(upper=2.0)
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[0.5]])),
        refinement="sqp",
        constraint_backoff=1e-3,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.returned_phase == "search"
    assert result.problem is problem
    refined = result.refinement_result
    assert 0.5009 <= refined.point[0] <= 0.5011
    assert refined.feasible is True
    assert_allclose(refined.problem.bounds.lower, [0.002], rtol=0.0, atol=1e-15)
    # The retained refinement problem keeps the shifted residual 0.5 - x + 1e-3.
    shifted = refined.problem.evaluate_constraints([[0.5]])
    assert_allclose(shifted.inequality, [[1e-3]], rtol=1e-12)
    assert shifted.inequality_tolerance is not None
    assert_allclose(shifted.inequality_tolerance, [1e-4], rtol=1e-12)
    original = result.search_result.problem.evaluate_constraints([[0.5]])
    assert_allclose(original.inequality, [[0.0]], atol=0.0)


def test_tightened_refinement_check_qualifies_the_returned_design_once() -> None:
    """A returned tightened refinement design reuses its original-constraint check."""
    # Five rows: sampling x = 1 takes two, the refinement objective two, and the
    # refinement check of x = 0.6 against the original constraint the fifth.
    problem = replace(
        _half_bound_problem(upper=2.0),
        initial_design=np.array([[1.0]]),
        evaluation_budget=EvaluationBudget(total=5),
    )
    refinement = SolverSpec(
        "two-point-refinement", f"{__name__}._two_point_refinement_solver", None
    )
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[1.0]])),
        refinement=refinement,
        constraint_backoff=1e-3,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.returned_phase == "refinement"
    assert result.refinement_result.feasible is True
    assert result.status == OptimizationStatus.CONVERGED
    assert result.feasible is True
    assert result.success is True
    assert result.constraint_violation == 0.0
    assert (result.counts.objective, result.counts.constraints) == (3, 2)


def test_nested_tightened_phases_keep_every_back_off_after_the_run() -> None:
    """A back-off inside a tightened phase adds to the outer back-off in the retained problems."""
    problem = replace(_half_bound_problem(upper=2.0), initial_design=np.array([[1.5]]))
    nested = SolverSpec("nested-backoff", f"{__name__}._nested_backoff_solver", None)
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[1.5]])),
        refinement=nested,
        constraint_backoff=0.1,
    )
    assert isinstance(result, SequentialOptimizationResult)
    outer = result.refinement_result
    assert isinstance(outer, SequentialOptimizationResult)
    # At x = 0.8: original residual -0.3, outer back-off 0.1 gives -0.2, nested 0.02 -0.18.
    design = np.array([[0.8]])
    assert_allclose(result.problem.evaluate_constraints(design).inequality, [[-0.3]], rtol=1e-12)
    assert_allclose(outer.problem.evaluate_constraints(design).inequality, [[-0.2]], rtol=1e-12)
    assert_allclose(
        outer.search_result.problem.evaluate_constraints(design).inequality, [[-0.2]], rtol=1e-12
    )
    assert_allclose(
        outer.refinement_result.problem.evaluate_constraints(design).inequality,
        [[-0.18]],
        rtol=1e-12,
    )
