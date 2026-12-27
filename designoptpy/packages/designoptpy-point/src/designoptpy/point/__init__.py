# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Point optimization: search for the design values that minimize an objective.

A design is one vector of variable values. The package exports the problem types, every bundled
solver with its options and result type, and the ``solve`` workflow. The multiobjective solvers
return an archive of tradeoff designs instead of one design. :class:`OptimizationStatus` defines
every status that a result can report.

Importing the package imports every solver, but not Matplotlib. Import the plot functions from
:mod:`designoptpy.point.plotting`.

Examples
--------
>>> from designoptpy.point import OptimizationProblem, nelder_mead
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 0.3) ** 2,
...     initial_design=[1.0], lower=[0.0], upper=[1.0])
>>> result = nelder_mead(problem)
>>> result.status, round(float(result.point[0]), 4)
(<OptimizationStatus.CONVERGED: 'converged'>, 0.3)
"""

from designoptpy.point.adapters import scipy_differential_evolution, scipy_minimize
from designoptpy.point.coefficients import (
    CoefficientProbeOptions,
    extract_program_coefficients_symbolic,
)
from designoptpy.point.composite import (
    CompositeProblem,
    prox_box,
    prox_l1,
    prox_l2_ball,
    prox_nonnegative,
)
from designoptpy.point.differentiation import (
    BfgsInverseUpdateRecord,
    BfgsUpdateRecord,
    DerivativePolicy,
    HessianVectorFunction,
    bfgs_inverse_update,
    bfgs_inverse_update_with_record,
    damped_bfgs_hessian_update,
    dfp_inverse_update,
    finite_difference_gradient,
    finite_difference_gradient_and_hessian,
    finite_difference_hessian,
    finite_difference_jacobian,
    hessian_vector_product,
    is_negligible_step,
)
from designoptpy.point.equations import (
    EquationOptions,
    EquationProblem,
    EquationResult,
)
from designoptpy.point.evaluation import (
    EvaluationOptions,
    ObjectiveBaseTerms,
    ObjectiveEvaluator,
    ScalarizationOptions,
    evaluate_optimization_constraint,
    inverse_barrier,
    logarithmic_barrier,
    objective_base_terms,
    scalarize_linear,
    scalarize_quadratic,
    scalarize_worst_case,
    squared_equality_penalty,
    squared_inequality_penalty,
)
from designoptpy.point.factorization import (
    BunchKaufmanFactorization,
    bunch_kaufman,
    trust_region_secular_equation,
)
from designoptpy.point.intervals import (
    HessianBounds,
    Interval,
    estimate_hessian_bounds,
    hessian_eigenvalue_bounds,
)
from designoptpy.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
)
from designoptpy.point.line_search import (
    ApproximateWolfeOptions,
    BacktrackingOptions,
    BrentOptions,
    BrentSearchResult,
    GoldenSectionOptions,
    StrongWolfeOptions,
    approximate_wolfe_search,
    backtracking_search,
    brent_search,
    golden_section_search,
    strong_wolfe_search,
)
from designoptpy.point.methods._barrier import BarrierKkt
from designoptpy.point.methods._conic_evidence import ConicInfeasibilityCertificate
from designoptpy.point.methods._gradient import (
    GradientFunction,
    LineSearch,
    MeritLineSearch,
    objective_change_within_tolerance,
)
from designoptpy.point.methods._local_run import LocalRunRecord
from designoptpy.point.methods._sequential_model import SequentialModelResult
from designoptpy.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticOptimalityCertificate,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designoptpy.point.methods.admm import AdmmIteration, AdmmOptions
from designoptpy.point.methods.ant_colony import (
    AntColonyIteration,
    AntColonyOptions,
    ant_colony,
)
from designoptpy.point.methods.artificial_bee_colony import (
    ArtificialBeeColonyIteration,
    ArtificialBeeColonyOptions,
    artificial_bee_colony,
)
from designoptpy.point.methods.augmented_lagrangian import (
    AugmentedLagrangianIteration,
    AugmentedLagrangianOptions,
    AugmentedLagrangianResult,
    augmented_lagrangian,
)
from designoptpy.point.methods.basin_hopping import (
    BasinHoppingIteration,
    BasinHoppingOptions,
    BasinHoppingResult,
    basin_hopping,
)
from designoptpy.point.methods.bayesian_optimization import (
    AcquisitionOptimizerOutput,
    BayesianAcquisitionKind,
    BayesianFitContext,
    BayesianOptions,
    BayesianResponse,
    FeasibilityModel,
    GaussianBasisName,
    GaussianKernelName,
    GaussianProcess,
    GaussianProcessPrediction,
    SurrogateModel,
    bayesian_optimization,
    expected_improvement,
    fit_bayesian_model,
    probability_of_improvement,
)
from designoptpy.point.methods.bobyqa import (
    BobyqaIteration,
    BobyqaOptions,
    bobyqa,
)
from designoptpy.point.methods.branch_and_bound import (
    BranchAndBoundIteration,
    BranchAndBoundOptions,
    BranchAndBoundResult,
    branch_and_bound,
)
from designoptpy.point.methods.broyden import (
    BroydenIteration,
    BroydenOptions,
    broyden,
)
from designoptpy.point.methods.cobyla import (
    CobylaIteration,
    CobylaOptions,
    cobyla,
)
from designoptpy.point.methods.cobyqa import CobyqaIteration, CobyqaOptions, cobyqa
from designoptpy.point.methods.conic_interior_point import (
    ConicInteriorPointIteration,
    ConicInteriorPointOptions,
    ConicProgrammingResult,
    solve_conic_program,
)
from designoptpy.point.methods.conjugate_gradient import (
    ConjugacyCoefficientFunction,
    conjugate_gradient,
    dai_yuan_coefficient,
    fletcher_reeves_coefficient,
    hager_zhang_coefficient,
    hestenes_stiefel_coefficient,
    polak_ribiere_plus_coefficient,
)
from designoptpy.point.methods.constrained import (
    StationarityOptions,
    verify_constrained_stationarity,
)
from designoptpy.point.methods.controlled_random_search import (
    ControlledRandomSearchIteration,
    ControlledRandomSearchOptions,
    controlled_random_search,
)
from designoptpy.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    CovarianceMatrixAdaptationResult,
    CovarianceMatrixAdaptationRun,
    covariance_matrix_adaptation,
)
from designoptpy.point.methods.decomposition_evolution import (
    DecompositionEvolutionIteration,
    DecompositionEvolutionOptions,
    decomposition_evolution,
)
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.methods.dividing_rectangles import (
    DividingRectanglesIteration,
    DividingRectanglesOptions,
    DividingRectanglesResult,
    dividing_rectangles,
)
from designoptpy.point.methods.dogbox import (
    DogboxIteration,
    DogboxOptions,
    dogbox,
)
from designoptpy.point.methods.esch import EschIteration, EschOptions, esch
from designoptpy.point.methods.feasible_directions import (
    FeasibleDirectionsIteration,
    FeasibleDirectionsOptions,
    feasible_directions,
)
from designoptpy.point.methods.filter_sqp import (
    FilterSqpIteration,
    FilterSqpKkt,
    FilterSqpOptions,
    FilterSqpResult,
    filter_sqp,
)
from designoptpy.point.methods.gauss_newton import (
    GaussNewtonIteration,
    GaussNewtonOptions,
    gauss_newton,
)
from designoptpy.point.methods.generalized_reduced_gradient import (
    GeneralizedReducedGradientIteration,
    GeneralizedReducedGradientOptions,
    generalized_reduced_gradient,
)
from designoptpy.point.methods.genetic_algorithm import (
    GeneticAlgorithmOptions,
    arithmetic_crossover,
    boundary_mutation,
    genetic_algorithm,
    heuristic_crossover,
    inverse_fitness,
    laplace_crossover,
    normalized_fitness,
    power_mutation,
    roulette_wheel_selection,
    uniform_mutation,
    variable_exchange_crossover,
)
from designoptpy.point.methods.goal_attainment import (
    goal_attainment_problem,
    goal_outcomes,
    minimax_problem,
)
from designoptpy.point.methods.gradient_projection import (
    GradientProjectionIteration,
    GradientProjectionKkt,
    GradientProjectionOptions,
    GradientProjectionResult,
    gradient_projection,
)
from designoptpy.point.methods.hypervolume_evolution import (
    HypervolumeEvolutionIteration,
    HypervolumeEvolutionOptions,
    hypervolume_evolution,
)
from designoptpy.point.methods.implicit_filtering import (
    ImplicitFilteringIteration,
    ImplicitFilteringOptions,
    implicit_filtering,
)
from designoptpy.point.methods.interior_point import (
    InteriorPointIteration,
    InteriorPointOptions,
    InteriorPointResult,
    interior_point,
)
from designoptpy.point.methods.levenberg_marquardt import (
    LevenbergMarquardtIteration,
    LevenbergMarquardtOptions,
    LevenbergMarquardtResult,
    levenberg_marquardt,
)
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSIteration,
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designoptpy.point.methods.lincoa import (
    LincoaIteration,
    LincoaOptions,
    lincoa,
)
from designoptpy.point.methods.linear_least_squares import (
    LinearLeastSquaresIteration,
    LinearLeastSquaresOptions,
    LinearLeastSquaresResult,
    bounded_least_squares,
    nonnegative_least_squares,
)
from designoptpy.point.methods.linear_program import (
    LPBackendOptions,
    solve_linear_highs,
    solve_linear_interior_point,
)
from designoptpy.point.methods.method_of_moving_asymptotes import (
    MmaIteration,
    MmaOptions,
    MmaSubproblemResult,
    method_of_moving_asymptotes,
    mma_subproblem,
)
from designoptpy.point.methods.modified_newton import HessianFunction, modified_newton
from designoptpy.point.methods.multiobjective import (
    HypervolumeOptions,
    achievement_scalarizing_function,
    hypervolume_contributions,
    ideal_point,
    nadir_estimate,
    nondominated_mask,
    normalize_by_intercepts,
    pareto_hypervolume,
    reference_directions,
)
from designoptpy.point.methods.multiobjective_bayesian_optimization import (
    MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions,
    MultiobjectiveBayesianResult,
    multiobjective_bayesian_optimization,
)
from designoptpy.point.methods.multistart import (
    MultistartIteration,
    MultistartOptions,
    MultistartResult,
    multistart,
)
from designoptpy.point.methods.natural_evolution_strategy import (
    NaturalEvolutionStrategyIteration,
    NaturalEvolutionStrategyOptions,
    natural_evolution_strategy,
)
from designoptpy.point.methods.nelder_mead import (
    NelderMeadIteration,
    NelderMeadOptions,
    NelderMeadResult,
    nelder_mead,
)
from designoptpy.point.methods.newuoa import (
    NewuoaIteration,
    NewuoaOptions,
    newuoa,
)
from designoptpy.point.methods.nonlinear_branch_and_bound import (
    NonlinearBranchAndBoundIteration,
    NonlinearBranchAndBoundOptions,
    NonlinearBranchAndBoundResult,
    nonlinear_branch_and_bound,
)
from designoptpy.point.methods.normal_boundary_intersection import (
    normal_boundary_intersection_problem,
)
from designoptpy.point.methods.outer_approximation import (
    OuterApproximationIteration,
    OuterApproximationOptions,
    OuterApproximationResult,
    outer_approximation,
)
from designoptpy.point.methods.pareto_search import ParetoSearchOptions, pareto_search
from designoptpy.point.methods.particle_swarm import ParticleSwarmOptions, particle_swarm
from designoptpy.point.methods.pattern_search import (
    PatternSearchOptions,
    PatternSearchResult,
    pattern_search,
)
from designoptpy.point.methods.penalty_barrier import (
    PenaltyIteration,
    PenaltyOptions,
    penalty_barrier,
    penalty_factor_update,
)
from designoptpy.point.methods.population import (
    PopulationState,
    best_objective_change,
    population_objective_range,
)
from designoptpy.point.methods.powell_conjugate_directions import (
    PowellConjugateDirectionsIteration,
    PowellConjugateDirectionsOptions,
    powell_conjugate_directions,
)
from designoptpy.point.methods.powell_hybrid import (
    PowellHybridIteration,
    PowellHybridOptions,
    powell_hybrid,
)
from designoptpy.point.methods.proximal_gradient import (
    ProximalGradientIteration,
    ProximalGradientOptions,
    ProximalGradientResult,
    proximal_gradient,
)
from designoptpy.point.methods.quadratic_interior_point import (
    QuadraticInteriorPointIteration,
    QuadraticInteriorPointOptions,
)
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.radial_basis_optimization import (
    RadialBasisIteration,
    RadialBasisOptions,
    radial_basis_optimization,
)
from designoptpy.point.methods.random_forest_optimization import (
    RandomForestIteration,
    RandomForestOptions,
    random_forest_optimization,
)
from designoptpy.point.methods.reduced_hessian_sqp import (
    ReducedHessianSqpIteration,
    ReducedHessianSqpOptions,
    reduced_hessian_sqp,
)
from designoptpy.point.methods.sampling_optimization import (
    SamplingOptions,
    sampling_optimization,
)
from designoptpy.point.methods.scalarized_pareto_front import (
    ScalarizedParetoFrontOptions,
    ScalarizedParetoFrontResult,
    ScalarizedParetoIteration,
    ScalarizedSubproblem,
    achievement_problem,
    chebyshev_problem,
    epsilon_constraint_problem,
    scalarized_pareto_front,
)
from designoptpy.point.methods.sequential_linear_programming import (
    SlpIteration,
    SlpOptions,
    SlpResult,
    absolute_move_limits,
    relative_move_limits,
    sequential_linear_programming,
)
from designoptpy.point.methods.sequential_quadratic_programming import (
    SqpIteration,
    SqpOptions,
    SqpResult,
    sequential_quadratic_programming,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.methods.simplicial_homology_global_optimization import (
    SimplicialHomologyIteration,
    SimplicialHomologyOptions,
    SimplicialHomologyResult,
    simplicial_homology_global_optimization,
)
from designoptpy.point.methods.simulated_annealing import (
    SimulatedAnnealingIteration,
    SimulatedAnnealingOptions,
    SimulatedAnnealingResult,
    simulated_annealing,
)
from designoptpy.point.methods.spatial_branch_and_bound import (
    SpatialBranchAndBoundIteration,
    SpatialBranchAndBoundOptions,
    SpatialBranchAndBoundResult,
    spatial_branch_and_bound,
)
from designoptpy.point.methods.spectral_projected_gradient import (
    SpectralProjectedGradientIteration,
    SpectralProjectedGradientOptions,
    spectral_projected_gradient,
)
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.methods.stochastic_gradient import (
    StochasticGradientIteration,
    StochasticGradientOptions,
    StochasticGradientResult,
    stochastic_gradient,
)
from designoptpy.point.methods.stochastic_ranking_evolution_strategy import (
    StochasticRankingEvolutionStrategyIteration,
    StochasticRankingEvolutionStrategyOptions,
    stochastic_ranking_evolution_strategy,
)
from designoptpy.point.methods.stogo import StogoIteration, StogoOptions, StogoResult, stogo
from designoptpy.point.methods.strength_pareto_evolution import (
    StrengthParetoEvolutionIteration,
    StrengthParetoEvolutionOptions,
    strength_pareto_evolution,
)
from designoptpy.point.methods.subplex import (
    SubplexIteration,
    SubplexOptions,
    subplex,
)
from designoptpy.point.methods.successive_halving import (
    SuccessiveHalvingIteration,
    SuccessiveHalvingOptions,
    SuccessiveHalvingResult,
    successive_halving,
)
from designoptpy.point.methods.tree_parzen_estimator import (
    TreeParzenEstimatorIteration,
    TreeParzenEstimatorOptions,
    tree_parzen_estimator,
)
from designoptpy.point.methods.truncated_newton import (
    TruncatedNewtonIteration,
    TruncatedNewtonOptions,
    truncated_newton,
)
from designoptpy.point.methods.trust_region import (
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
)
from designoptpy.point.methods.trust_region_reflective import (
    TrustRegionReflectiveIteration,
    TrustRegionReflectiveOptions,
    trust_region_reflective,
)
from designoptpy.point.methods.trust_region_sqp import (
    TrustRegionSqpIteration,
    TrustRegionSqpOptions,
    TrustRegionSqpResult,
    trust_region_sqp,
)
from designoptpy.point.methods.uobyqa import (
    UobyqaIteration,
    UobyqaOptions,
    uobyqa,
)
from designoptpy.point.multi_fidelity import MultiFidelityCounts, MultiFidelityProblem
from designoptpy.point.options import (
    ConjugateGradientOptions,
    FeasibleStartOptions,
    LocalOptions,
    ModifiedNewtonOptions,
    PopulationOptions,
    QuasiNewtonOptions,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    normalize_constraint_matrix,
)
from designoptpy.point.program_models import (
    ConicProgram,
    LinearLeastSquares,
    LinearProgram,
    NonnegativeCone,
    PositiveSemidefiniteCone,
    QuadraticProgram,
    SecondOrderCone,
    typed_program_to_problem,
)
from designoptpy.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designoptpy.point.results import (
    BayesianOptimizationResult,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    ConvergenceFunction,
    ConvergenceState,
    EvaluationBudgetExceededError,
    GradientOptimizationResult,
    InfeasibilityCandidate,
    InfeasibilityCertificate,
    LinearProgrammingResult,
    LineSearchResult,
    MultiobjectiveOptimizationResult,
    ObjectiveEvaluation,
    ObjectiveEvaluationBatch,
    OptimizationResult,
    OptimizationStatus,
    PopulationOptimizationResult,
    SamplingResult,
    SequentialOptimizationResult,
    SimplexBasis,
    SimplexDualCertificate,
    StationarityEvidence,
)
from designoptpy.point.stochastic import (
    StochasticProblem,
)
from designoptpy.point.workflow_dispatch import SolverSpec, describe_solver, list_solvers, solve
from designoptpy.point.workflow_logging import ConstraintLogger, ObjectiveLogger
from designoptpy.point.workflow_mapping import (
    MappedOptimizationResult,
    MappedParetoResult,
    optimize_performance_score,
    optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
)
from designoptpy.point.workflow_wrappers import backed_off_bounds, nonlinear_constraint_violation

__all__ = [
    "AcquisitionOptimizerOutput",
    "ActiveSetOptions",
    "AdmmIteration",
    "AdmmOptions",
    "AntColonyIteration",
    "AntColonyOptions",
    "ApproximateWolfeOptions",
    "ArtificialBeeColonyIteration",
    "ArtificialBeeColonyOptions",
    "AugmentedLagrangianIteration",
    "AugmentedLagrangianOptions",
    "AugmentedLagrangianResult",
    "BacktrackingOptions",
    "BarrierKkt",
    "BasinHoppingIteration",
    "BasinHoppingOptions",
    "BasinHoppingResult",
    "BayesianAcquisitionKind",
    "BayesianFitContext",
    "BayesianOptimizationResult",
    "BayesianOptions",
    "BayesianResponse",
    "BfgsInverseUpdateRecord",
    "BfgsUpdateRecord",
    "BobyqaIteration",
    "BobyqaOptions",
    "Bounds",
    "BranchAndBoundIteration",
    "BranchAndBoundOptions",
    "BranchAndBoundResult",
    "BrentOptions",
    "BrentSearchResult",
    "BroydenIteration",
    "BroydenOptions",
    "BunchKaufmanFactorization",
    "CobylaIteration",
    "CobylaOptions",
    "CobyqaIteration",
    "CobyqaOptions",
    "CoefficientProbeOptions",
    "CompositeProblem",
    "ConicInfeasibilityCertificate",
    "ConicInteriorPointIteration",
    "ConicInteriorPointOptions",
    "ConicProgram",
    "ConicProgrammingResult",
    "ConjugacyCoefficientFunction",
    "ConjugateGradientOptions",
    "ConstrainedOptimizationResult",
    "ConstraintLinearization",
    "ConstraintLogger",
    "ConstraintValues",
    "ControlledRandomSearchIteration",
    "ControlledRandomSearchOptions",
    "ConvergenceFunction",
    "ConvergenceState",
    "CovarianceMatrixAdaptationIteration",
    "CovarianceMatrixAdaptationOptions",
    "CovarianceMatrixAdaptationResult",
    "CovarianceMatrixAdaptationRun",
    "DecompositionEvolutionIteration",
    "DecompositionEvolutionOptions",
    "DerivativePolicy",
    "DifferentialEvolutionOptions",
    "DividingRectanglesIteration",
    "DividingRectanglesOptions",
    "DividingRectanglesResult",
    "DogboxIteration",
    "DogboxOptions",
    "EquationOptions",
    "EquationProblem",
    "EquationResult",
    "EschIteration",
    "EschOptions",
    "EvaluationBudget",
    "EvaluationBudgetExceededError",
    "EvaluationOptions",
    "FeasibilityModel",
    "FeasibleDirectionsIteration",
    "FeasibleDirectionsOptions",
    "FeasibleStartOptions",
    "FilterSqpIteration",
    "FilterSqpKkt",
    "FilterSqpOptions",
    "FilterSqpResult",
    "GaussNewtonIteration",
    "GaussNewtonOptions",
    "GaussianBasisName",
    "GaussianKernelName",
    "GaussianProcess",
    "GaussianProcessPrediction",
    "GeneralizedReducedGradientIteration",
    "GeneralizedReducedGradientOptions",
    "GeneticAlgorithmOptions",
    "GoldenSectionOptions",
    "GradientFunction",
    "GradientOptimizationResult",
    "GradientProjectionIteration",
    "GradientProjectionKkt",
    "GradientProjectionOptions",
    "GradientProjectionResult",
    "HessianBounds",
    "HessianFunction",
    "HessianVectorFunction",
    "HypervolumeEvolutionIteration",
    "HypervolumeEvolutionOptions",
    "HypervolumeOptions",
    "ImplicitFilteringIteration",
    "ImplicitFilteringOptions",
    "InfeasibilityCandidate",
    "InfeasibilityCertificate",
    "InteriorPointIteration",
    "InteriorPointOptions",
    "InteriorPointResult",
    "Interval",
    "LPBackendOptions",
    "LeastSquaresOptions",
    "LeastSquaresProblem",
    "LeastSquaresResult",
    "LevenbergMarquardtIteration",
    "LevenbergMarquardtOptions",
    "LevenbergMarquardtResult",
    "LimitedMemoryBFGSIteration",
    "LimitedMemoryBFGSOptions",
    "LincoaIteration",
    "LincoaOptions",
    "LineSearch",
    "LineSearchResult",
    "LinearConstraints",
    "LinearLeastSquares",
    "LinearLeastSquaresIteration",
    "LinearLeastSquaresOptions",
    "LinearLeastSquaresResult",
    "LinearProgram",
    "LinearProgrammingResult",
    "LocalOptions",
    "LocalRunRecord",
    "MappedOptimizationResult",
    "MappedParetoResult",
    "MeritLineSearch",
    "MmaIteration",
    "MmaOptions",
    "MmaSubproblemResult",
    "ModifiedNewtonOptions",
    "MultiFidelityCounts",
    "MultiFidelityProblem",
    "MultiobjectiveBayesianIteration",
    "MultiobjectiveBayesianOptions",
    "MultiobjectiveBayesianResult",
    "MultiobjectiveOptimizationResult",
    "MultistartIteration",
    "MultistartOptions",
    "MultistartResult",
    "NaturalEvolutionStrategyIteration",
    "NaturalEvolutionStrategyOptions",
    "NelderMeadIteration",
    "NelderMeadOptions",
    "NelderMeadResult",
    "NewuoaIteration",
    "NewuoaOptions",
    "NonlinearBranchAndBoundIteration",
    "NonlinearBranchAndBoundOptions",
    "NonlinearBranchAndBoundResult",
    "NonlinearConstraints",
    "NonnegativeCone",
    "ObjectiveBaseTerms",
    "ObjectiveEvaluation",
    "ObjectiveEvaluationBatch",
    "ObjectiveEvaluator",
    "ObjectiveLogger",
    "OptimizationProblem",
    "OptimizationResult",
    "OptimizationStatus",
    "OuterApproximationIteration",
    "OuterApproximationOptions",
    "OuterApproximationResult",
    "ParetoSearchOptions",
    "ParticleSwarmOptions",
    "PatternSearchOptions",
    "PatternSearchResult",
    "PenaltyIteration",
    "PenaltyOptions",
    "PopulationOptimizationResult",
    "PopulationOptions",
    "PopulationState",
    "PositiveSemidefiniteCone",
    "PowellConjugateDirectionsIteration",
    "PowellConjugateDirectionsOptions",
    "PowellHybridIteration",
    "PowellHybridOptions",
    "ProximalGradientIteration",
    "ProximalGradientOptions",
    "ProximalGradientResult",
    "QuadraticInteriorPointIteration",
    "QuadraticInteriorPointOptions",
    "QuadraticOptimalityCertificate",
    "QuadraticProgram",
    "QuadraticProgrammingResult",
    "QuasiNewtonOptions",
    "RadialBasisIteration",
    "RadialBasisOptions",
    "RandomForestIteration",
    "RandomForestOptions",
    "ReducedHessianSqpIteration",
    "ReducedHessianSqpOptions",
    "SamplingOptions",
    "SamplingResult",
    "ScalarizationOptions",
    "ScalarizedParetoFrontOptions",
    "ScalarizedParetoFrontResult",
    "ScalarizedParetoIteration",
    "ScalarizedSubproblem",
    "SecondOrderCone",
    "SequentialModelResult",
    "SequentialOptimizationResult",
    "SimplexBasis",
    "SimplexDualCertificate",
    "SimplexOptions",
    "SimplicialHomologyIteration",
    "SimplicialHomologyOptions",
    "SimplicialHomologyResult",
    "SimulatedAnnealingIteration",
    "SimulatedAnnealingOptions",
    "SimulatedAnnealingResult",
    "SlpIteration",
    "SlpOptions",
    "SlpResult",
    "SolverSpec",
    "SpatialBranchAndBoundIteration",
    "SpatialBranchAndBoundOptions",
    "SpatialBranchAndBoundResult",
    "SpectralProjectedGradientIteration",
    "SpectralProjectedGradientOptions",
    "SqpIteration",
    "SqpOptions",
    "SqpResult",
    "StationarityEvidence",
    "StationarityOptions",
    "StochasticGradientIteration",
    "StochasticGradientOptions",
    "StochasticGradientResult",
    "StochasticProblem",
    "StochasticRankingEvolutionStrategyIteration",
    "StochasticRankingEvolutionStrategyOptions",
    "StogoIteration",
    "StogoOptions",
    "StogoResult",
    "StrengthParetoEvolutionIteration",
    "StrengthParetoEvolutionOptions",
    "StrongWolfeOptions",
    "SubplexIteration",
    "SubplexOptions",
    "SuccessiveHalvingIteration",
    "SuccessiveHalvingOptions",
    "SuccessiveHalvingResult",
    "SurrogateModel",
    "TreeParzenEstimatorIteration",
    "TreeParzenEstimatorOptions",
    "TruncatedNewtonIteration",
    "TruncatedNewtonOptions",
    "TrustRegionIteration",
    "TrustRegionOptions",
    "TrustRegionReflectiveIteration",
    "TrustRegionReflectiveOptions",
    "TrustRegionResult",
    "TrustRegionSqpIteration",
    "TrustRegionSqpOptions",
    "TrustRegionSqpResult",
    "UobyqaIteration",
    "UobyqaOptions",
    "absolute_move_limits",
    "achievement_problem",
    "achievement_scalarizing_function",
    "ant_colony",
    "approximate_wolfe_search",
    "arithmetic_crossover",
    "artificial_bee_colony",
    "augmented_lagrangian",
    "backed_off_bounds",
    "backtracking_search",
    "basin_hopping",
    "bayesian_optimization",
    "best_objective_change",
    "bfgs_inverse_update",
    "bfgs_inverse_update_with_record",
    "bobyqa",
    "boundary_mutation",
    "bounded_least_squares",
    "branch_and_bound",
    "brent_search",
    "broyden",
    "bunch_kaufman",
    "chebyshev_problem",
    "cobyla",
    "cobyqa",
    "conjugate_gradient",
    "controlled_random_search",
    "covariance_matrix_adaptation",
    "dai_yuan_coefficient",
    "damped_bfgs_hessian_update",
    "decomposition_evolution",
    "describe_solver",
    "dfp_inverse_update",
    "differential_evolution",
    "dividing_rectangles",
    "dogbox",
    "epsilon_constraint_problem",
    "esch",
    "estimate_hessian_bounds",
    "evaluate_optimization_constraint",
    "expected_improvement",
    "extract_program_coefficients_symbolic",
    "feasible_directions",
    "filter_sqp",
    "finite_difference_gradient",
    "finite_difference_gradient_and_hessian",
    "finite_difference_hessian",
    "finite_difference_jacobian",
    "fit_bayesian_model",
    "fletcher_reeves_coefficient",
    "gauss_newton",
    "generalized_reduced_gradient",
    "genetic_algorithm",
    "goal_attainment_problem",
    "goal_outcomes",
    "golden_section_search",
    "gradient_projection",
    "hager_zhang_coefficient",
    "hessian_eigenvalue_bounds",
    "hessian_vector_product",
    "hestenes_stiefel_coefficient",
    "heuristic_crossover",
    "hypervolume_contributions",
    "hypervolume_evolution",
    "ideal_point",
    "implicit_filtering",
    "interior_point",
    "inverse_barrier",
    "inverse_fitness",
    "is_negligible_step",
    "laplace_crossover",
    "levenberg_marquardt",
    "limited_memory_bfgs",
    "lincoa",
    "list_solvers",
    "logarithmic_barrier",
    "method_of_moving_asymptotes",
    "minimax_problem",
    "mma_subproblem",
    "modified_newton",
    "multiobjective_bayesian_optimization",
    "multistart",
    "nadir_estimate",
    "natural_evolution_strategy",
    "nelder_mead",
    "newuoa",
    "nondominated_mask",
    "nonlinear_branch_and_bound",
    "nonlinear_constraint_violation",
    "nonnegative_least_squares",
    "normal_boundary_intersection_problem",
    "normalize_by_intercepts",
    "normalize_constraint_matrix",
    "normalized_fitness",
    "objective_base_terms",
    "objective_change_within_tolerance",
    "optimization_linear_programming",
    "optimization_quadratic_programming",
    "optimize_performance_score",
    "optimize_quantities_of_interest",
    "optimize_quantities_of_interest_pareto",
    "outer_approximation",
    "pareto_hypervolume",
    "pareto_search",
    "particle_swarm",
    "pattern_search",
    "penalty_barrier",
    "penalty_factor_update",
    "polak_ribiere_plus_coefficient",
    "population_objective_range",
    "powell_conjugate_directions",
    "powell_hybrid",
    "power_mutation",
    "probability_of_improvement",
    "prox_box",
    "prox_l1",
    "prox_l2_ball",
    "prox_nonnegative",
    "proximal_gradient",
    "quasi_newton",
    "radial_basis_optimization",
    "random_forest_optimization",
    "reduced_hessian_sqp",
    "reference_directions",
    "relative_move_limits",
    "roulette_wheel_selection",
    "sampling_optimization",
    "scalarize_linear",
    "scalarize_quadratic",
    "scalarize_worst_case",
    "scalarized_pareto_front",
    "scipy_differential_evolution",
    "scipy_minimize",
    "sequential_linear_programming",
    "sequential_quadratic_programming",
    "simplex",
    "simplicial_homology_global_optimization",
    "simulated_annealing",
    "solve",
    "solve_conic_program",
    "solve_linear_highs",
    "solve_linear_interior_point",
    "solve_quadratic_program",
    "spatial_branch_and_bound",
    "spectral_projected_gradient",
    "squared_equality_penalty",
    "squared_inequality_penalty",
    "steepest_descent",
    "stochastic_gradient",
    "stochastic_ranking_evolution_strategy",
    "stogo",
    "strength_pareto_evolution",
    "strong_wolfe_search",
    "subplex",
    "successive_halving",
    "tree_parzen_estimator",
    "truncated_newton",
    "trust_region",
    "trust_region_reflective",
    "trust_region_secular_equation",
    "trust_region_sqp",
    "typed_program_to_problem",
    "uniform_mutation",
    "uobyqa",
    "variable_exchange_crossover",
    "verify_constrained_stationarity",
]
