"""Expose numerical optimization methods, options, results, and plotting entry points.

Load solver and plotting modules when callers request their public exports.
Lazy loading avoids importing every solver during package initialization.

A public export is a name available from this package.
Lazy loading imports its module only when requested.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from designopt.point._accounting import EvaluationBudgetExceededError
    from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
    from designopt.point.coefficients import CoefficientProbeOptions
    from designopt.point.differentiation import (
        bfgs_hessian_update,
        bfgs_inverse_update,
        finite_difference_gradient,
        finite_difference_hessian,
        finite_difference_jacobian,
        is_negligible_step,
    )
    from designopt.point.evaluation import (
        EvaluationOptions,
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
    from designopt.point.least_squares import (
        LeastSquaresOptions,
        LeastSquaresProblem,
        LeastSquaresResult,
    )
    from designopt.point.line_search import (
        BacktrackingOptions,
        GoldenSectionOptions,
        backtracking_search,
        golden_section_search,
    )
    from designopt.point.methods._constrained import StationarityOptions
    from designopt.point.methods._population import (
        PopulationState,
        convergence_criterion_max_population_variance,
        convergence_criterion_optimum_candidate_variance,
    )
    from designopt.point.methods.active_set import (
        ActiveSetOptions,
        QuadraticProgrammingResult,
        solve_quadratic_program,
    )
    from designopt.point.methods.augmented_lagrangian import (
        AugmentedLagrangianIteration,
        AugmentedLagrangianOptions,
        augmented_lagrangian,
    )
    from designopt.point.methods.bayesian_optimization import (
        BayesianOptimizationResult,
        BayesianOptions,
        GaussianProcess,
        GaussianProcessPrediction,
        bayesian_optimization,
        expected_improvement,
        probability_of_improvement,
    )
    from designopt.point.methods.conjugate_gradient import (
        conjugate_gradient,
        fletcher_reeves_coefficient,
    )
    from designopt.point.methods.covariance_matrix_adaptation import (
        CovarianceMatrixAdaptationIteration,
        CovarianceMatrixAdaptationOptions,
        covariance_matrix_adaptation,
    )
    from designopt.point.methods.differential_evolution import (
        DifferentialEvolutionOptions,
        differential_evolution,
    )
    from designopt.point.methods.gauss_newton import (
        GaussNewtonIteration,
        GaussNewtonOptions,
        gauss_newton,
    )
    from designopt.point.methods.genetic_algorithm import (
        GeneticAlgorithmOptions,
        arithmetic_crossover,
        boundary_mutation,
        genetic_algorithm,
        heuristic_crossover,
        inverse_fitness,
        normalized_fitness,
        roulette_wheel_selection,
        uniform_mutation,
        variable_exchange_crossover,
    )
    from designopt.point.methods.levenberg_marquardt import (
        LevenbergMarquardtIteration,
        LevenbergMarquardtOptions,
        levenberg_marquardt,
    )
    from designopt.point.methods.limited_memory_bfgs import (
        LimitedMemoryBFGSIteration,
        LimitedMemoryBFGSOptions,
        limited_memory_bfgs,
    )
    from designopt.point.methods.linear_program import LPBackendOptions, solve_linear_program
    from designopt.point.methods.method_of_moving_asymptotes import (
        MmaOptions,
        MmaSubproblemResult,
        method_of_moving_asymptotes,
        mma_subproblem,
    )
    from designopt.point.methods.modified_newton import ModifiedNewtonOptions, modified_newton
    from designopt.point.methods.nelder_mead import (
        NelderMeadIteration,
        NelderMeadOptions,
        nelder_mead,
    )
    from designopt.point.methods.pareto_search import (
        ParetoSearchOptions,
        nondominated_mask,
        pareto_search,
    )
    from designopt.point.methods.particle_swarm import ParticleSwarmOptions, particle_swarm
    from designopt.point.methods.pattern_search import (
        PatternSearchOptions,
        PatternSearchResult,
        pattern_search,
    )
    from designopt.point.methods.penalty_barrier import (
        PenaltyIteration,
        PenaltyOptions,
        penalty_barrier,
        penalty_factor_update,
    )
    from designopt.point.methods.quasi_newton import quasi_newton
    from designopt.point.methods.sampling_optimization import (
        SamplingOptions,
        SamplingResult,
        sampling_optimization,
    )
    from designopt.point.methods.sequential_linear_programming import (
        SlpOptions,
        absolute_move_limits,
        relative_move_limits,
        sequential_linear_programming,
    )
    from designopt.point.methods.sequential_quadratic_programming import (
        SqpOptions,
        sequential_quadratic_programming,
    )
    from designopt.point.methods.simplex import SimplexOptions, simplex
    from designopt.point.methods.steepest_descent import steepest_descent
    from designopt.point.methods.trust_region import (
        TrustRegionIteration,
        TrustRegionOptions,
        trust_region,
    )
    from designopt.point.options import FeasibleStartOptions, LocalOptions, PopulationOptions
    from designopt.point.plotting import (
        AnimationController,
        AnimationOptions,
        PlotOptions,
        PlotResult,
        ProgressStyleOptions,
        SliderOptions,
        animate_population,
        plot_bayesian,
        plot_bayesian_progress_1d,
        plot_constraint_optimization_progress,
        plot_create_gif_video_slider,
        plot_differential_evolution_progress,
        plot_genetic_algorithm_progress,
        plot_gradients,
        plot_line_search,
        plot_objective_value_progress_2d,
        plot_objective_value_progress_nd,
        plot_particle_swarm_progress,
        plot_point_gradient_progress,
        plot_point_line_search_progress,
        plot_point_multiobjective_optimization_results,
        plot_point_optimization_contour_2d,
        plot_point_optimization_results,
        plot_population,
        plot_population_progress,
        plot_results,
    )
    from designopt.point.problem import (
        Bounds,
        ConstraintValues,
        EvaluationBudget,
        LinearConstraints,
        NonlinearConstraints,
        OptimizationProblem,
        normalize_constraint_matrix,
    )
    from designopt.point.program_models import (
        LinearProgram,
        QuadraticProgram,
        typed_program_to_problem,
    )
    from designopt.point.programming import (
        optimization_linear_programming,
        optimization_quadratic_programming,
    )
    from designopt.point.results import (
        ConstrainedOptimizationResult,
        GradientOptimizationResult,
        LinearProgrammingResult,
        LineSearchResult,
        MultiobjectiveOptimizationResult,
        ObjectiveEvaluation,
        OptimizationResult,
        OptimizationStatus,
        PopulationOptimizationResult,
        SequentialOptimizationResult,
    )
    from designopt.point.workflow_contracts import MappedOptimizationResult
    from designopt.point.workflow_dispatch import SolverSpec, describe_solver, list_solvers, solve
    from designopt.point.workflow_logging import ConstraintLogger, ObjectiveLogger
    from designopt.point.workflow_mapping import (
        optimize_performance_score,
        optimize_quantities_of_interest,
    )
    from designopt.point.workflow_wrappers import (
        nonlinear_constraint_violation,
        optimization_constrained_local_wrapper,
        optimization_genetic_algorithm_wrapper,
        optimization_pareto_search_wrapper,
        optimization_pattern_search_local_wrapper,
        optimization_pattern_search_wrapper,
    )

_EXPORT_MODULES = {
    "PenaltyIteration": "designopt.point.methods.penalty_barrier",
    "CoefficientProbeOptions": "designopt.point.coefficients",
    "LPBackendOptions": "designopt.point.methods.linear_program",
    "StationarityOptions": "designopt.point.methods._constrained",
    "FeasibleStartOptions": "designopt.point.options",
    "EvaluationBudget": "designopt.point.problem",
    "EvaluationBudgetExceededError": "designopt.point._accounting",
    "normalize_constraint_matrix": "designopt.point.problem",
    "typed_program_to_problem": "designopt.point.program_models",
    "SolverSpec": "designopt.point.workflow_dispatch",
    "LeastSquaresOptions": "designopt.point.least_squares",
    "LeastSquaresProblem": "designopt.point.least_squares",
    "LeastSquaresResult": "designopt.point.least_squares",
    "AugmentedLagrangianOptions": "designopt.point.methods.augmented_lagrangian",
    "AugmentedLagrangianIteration": "designopt.point.methods.augmented_lagrangian",
    "augmented_lagrangian": "designopt.point.methods.augmented_lagrangian",
    "TrustRegionOptions": "designopt.point.methods.trust_region",
    "TrustRegionIteration": "designopt.point.methods.trust_region",
    "trust_region": "designopt.point.methods.trust_region",
    "LimitedMemoryBFGSOptions": "designopt.point.methods.limited_memory_bfgs",
    "LimitedMemoryBFGSIteration": "designopt.point.methods.limited_memory_bfgs",
    "limited_memory_bfgs": "designopt.point.methods.limited_memory_bfgs",
    "NelderMeadOptions": "designopt.point.methods.nelder_mead",
    "NelderMeadIteration": "designopt.point.methods.nelder_mead",
    "nelder_mead": "designopt.point.methods.nelder_mead",
    "CovarianceMatrixAdaptationOptions": "designopt.point.methods.covariance_matrix_adaptation",
    "CovarianceMatrixAdaptationIteration": "designopt.point.methods.covariance_matrix_adaptation",
    "covariance_matrix_adaptation": "designopt.point.methods.covariance_matrix_adaptation",
    "GaussNewtonOptions": "designopt.point.methods.gauss_newton",
    "GaussNewtonIteration": "designopt.point.methods.gauss_newton",
    "gauss_newton": "designopt.point.methods.gauss_newton",
    "LevenbergMarquardtOptions": "designopt.point.methods.levenberg_marquardt",
    "LevenbergMarquardtIteration": "designopt.point.methods.levenberg_marquardt",
    "levenberg_marquardt": "designopt.point.methods.levenberg_marquardt",
    "scipy_differential_evolution": "designopt.point.adapters",
    "scipy_minimize": "designopt.point.adapters",
    "GaussianProcess": "designopt.point.methods.bayesian_optimization",
    "GaussianProcessPrediction": "designopt.point.methods.bayesian_optimization",
    "bayesian_optimization": "designopt.point.methods.bayesian_optimization",
    "expected_improvement": "designopt.point.methods.bayesian_optimization",
    "probability_of_improvement": "designopt.point.methods.bayesian_optimization",
    "absolute_move_limits": "designopt.point.methods.sequential_linear_programming",
    "method_of_moving_asymptotes": "designopt.point.methods.method_of_moving_asymptotes",
    "mma_subproblem": "designopt.point.methods.method_of_moving_asymptotes",
    "penalty_barrier": "designopt.point.methods.penalty_barrier",
    "penalty_factor_update": "designopt.point.methods.penalty_barrier",
    "relative_move_limits": "designopt.point.methods.sequential_linear_programming",
    "sequential_linear_programming": "designopt.point.methods.sequential_linear_programming",
    "sequential_quadratic_programming": "designopt.point.methods.sequential_quadratic_programming",
    "bfgs_hessian_update": "designopt.point.differentiation",
    "bfgs_inverse_update": "designopt.point.differentiation",
    "finite_difference_gradient": "designopt.point.differentiation",
    "finite_difference_hessian": "designopt.point.differentiation",
    "finite_difference_jacobian": "designopt.point.differentiation",
    "is_negligible_step": "designopt.point.differentiation",
    "EvaluationOptions": "designopt.point.evaluation",
    "ObjectiveEvaluator": "designopt.point.evaluation",
    "ScalarizationOptions": "designopt.point.evaluation",
    "evaluate_optimization_constraint": "designopt.point.evaluation",
    "inverse_barrier": "designopt.point.evaluation",
    "logarithmic_barrier": "designopt.point.evaluation",
    "objective_base_terms": "designopt.point.evaluation",
    "scalarize_linear": "designopt.point.evaluation",
    "scalarize_quadratic": "designopt.point.evaluation",
    "scalarize_worst_case": "designopt.point.evaluation",
    "squared_equality_penalty": "designopt.point.evaluation",
    "squared_inequality_penalty": "designopt.point.evaluation",
    "BacktrackingOptions": "designopt.point.line_search",
    "GoldenSectionOptions": "designopt.point.line_search",
    "backtracking_search": "designopt.point.line_search",
    "golden_section_search": "designopt.point.line_search",
    "conjugate_gradient": "designopt.point.methods.conjugate_gradient",
    "fletcher_reeves_coefficient": "designopt.point.methods.conjugate_gradient",
    "modified_newton": "designopt.point.methods.modified_newton",
    "quasi_newton": "designopt.point.methods.quasi_newton",
    "steepest_descent": "designopt.point.methods.steepest_descent",
    "nondominated_mask": "designopt.point.methods.pareto_search",
    "pareto_search": "designopt.point.methods.pareto_search",
    "ActiveSetOptions": "designopt.point.methods.active_set",
    "BayesianOptions": "designopt.point.methods.bayesian_optimization",
    "DifferentialEvolutionOptions": "designopt.point.methods.differential_evolution",
    "GeneticAlgorithmOptions": "designopt.point.methods.genetic_algorithm",
    "LocalOptions": "designopt.point.options",
    "MmaOptions": "designopt.point.methods.method_of_moving_asymptotes",
    "MmaSubproblemResult": "designopt.point.methods.method_of_moving_asymptotes",
    "ModifiedNewtonOptions": "designopt.point.methods.modified_newton",
    "ParetoSearchOptions": "designopt.point.methods.pareto_search",
    "ParticleSwarmOptions": "designopt.point.methods.particle_swarm",
    "PatternSearchOptions": "designopt.point.methods.pattern_search",
    "PenaltyOptions": "designopt.point.methods.penalty_barrier",
    "PopulationOptions": "designopt.point.options",
    "SamplingOptions": "designopt.point.methods.sampling_optimization",
    "SimplexOptions": "designopt.point.methods.simplex",
    "SlpOptions": "designopt.point.methods.sequential_linear_programming",
    "SqpOptions": "designopt.point.methods.sequential_quadratic_programming",
    "pattern_search": "designopt.point.methods.pattern_search",
    "AnimationController": "designopt.point.plotting",
    "AnimationOptions": "designopt.point.plotting",
    "PlotOptions": "designopt.point.plotting",
    "PlotResult": "designopt.point.plotting",
    "ProgressStyleOptions": "designopt.point.plotting",
    "SliderOptions": "designopt.point.plotting",
    "animate_population": "designopt.point.plotting",
    "plot_bayesian": "designopt.point.plotting",
    "plot_bayesian_progress_1d": "designopt.point.plotting",
    "plot_constraint_optimization_progress": "designopt.point.plotting",
    "plot_create_gif_video_slider": "designopt.point.plotting",
    "plot_differential_evolution_progress": "designopt.point.plotting",
    "plot_genetic_algorithm_progress": "designopt.point.plotting",
    "plot_gradients": "designopt.point.plotting",
    "plot_line_search": "designopt.point.plotting",
    "plot_objective_value_progress_2d": "designopt.point.plotting",
    "plot_objective_value_progress_nd": "designopt.point.plotting",
    "plot_particle_swarm_progress": "designopt.point.plotting",
    "plot_point_gradient_progress": "designopt.point.plotting",
    "plot_point_line_search_progress": "designopt.point.plotting",
    "plot_point_multiobjective_optimization_results": "designopt.point.plotting",
    "plot_point_optimization_contour_2d": "designopt.point.plotting",
    "plot_point_optimization_results": "designopt.point.plotting",
    "plot_population": "designopt.point.plotting",
    "plot_population_progress": "designopt.point.plotting",
    "plot_results": "designopt.point.plotting",
    "arithmetic_crossover": "designopt.point.methods.genetic_algorithm",
    "boundary_mutation": "designopt.point.methods.genetic_algorithm",
    "PopulationState": "designopt.point.methods._population",
    "convergence_criterion_max_population_variance": "designopt.point.methods._population",
    "convergence_criterion_optimum_candidate_variance": "designopt.point.methods._population",
    "differential_evolution": "designopt.point.methods.differential_evolution",
    "genetic_algorithm": "designopt.point.methods.genetic_algorithm",
    "heuristic_crossover": "designopt.point.methods.genetic_algorithm",
    "inverse_fitness": "designopt.point.methods.genetic_algorithm",
    "normalized_fitness": "designopt.point.methods.genetic_algorithm",
    "particle_swarm": "designopt.point.methods.particle_swarm",
    "roulette_wheel_selection": "designopt.point.methods.genetic_algorithm",
    "uniform_mutation": "designopt.point.methods.genetic_algorithm",
    "variable_exchange_crossover": "designopt.point.methods.genetic_algorithm",
    "Bounds": "designopt.point.problem",
    "ConstraintValues": "designopt.point.problem",
    "LinearConstraints": "designopt.point.problem",
    "NonlinearConstraints": "designopt.point.problem",
    "OptimizationProblem": "designopt.point.problem",
    "LinearProgram": "designopt.point.program_models",
    "QuadraticProgram": "designopt.point.program_models",
    "optimization_linear_programming": "designopt.point.programming",
    "optimization_quadratic_programming": "designopt.point.programming",
    "simplex": "designopt.point.methods.simplex",
    "solve_linear_program": "designopt.point.methods.linear_program",
    "solve_quadratic_program": "designopt.point.methods.active_set",
    "BayesianOptimizationResult": "designopt.point.methods.bayesian_optimization",
    "ConstrainedOptimizationResult": "designopt.point.results",
    "GradientOptimizationResult": "designopt.point.results",
    "LinearProgrammingResult": "designopt.point.results",
    "LineSearchResult": "designopt.point.results",
    "MultiobjectiveOptimizationResult": "designopt.point.results",
    "ObjectiveEvaluation": "designopt.point.results",
    "OptimizationResult": "designopt.point.results",
    "OptimizationStatus": "designopt.point.results",
    "PatternSearchResult": "designopt.point.methods.pattern_search",
    "PopulationOptimizationResult": "designopt.point.results",
    "QuadraticProgrammingResult": "designopt.point.methods.active_set",
    "SamplingResult": "designopt.point.methods.sampling_optimization",
    "SequentialOptimizationResult": "designopt.point.results",
    "sampling_optimization": "designopt.point.methods.sampling_optimization",
    "ConstraintLogger": "designopt.point.workflow_logging",
    "MappedOptimizationResult": "designopt.point.workflow_contracts",
    "ObjectiveLogger": "designopt.point.workflow_logging",
    "nonlinear_constraint_violation": "designopt.point.workflow_wrappers",
    "optimization_constrained_local_wrapper": "designopt.point.workflow_wrappers",
    "optimization_genetic_algorithm_wrapper": "designopt.point.workflow_wrappers",
    "optimization_pareto_search_wrapper": "designopt.point.workflow_wrappers",
    "optimization_pattern_search_local_wrapper": "designopt.point.workflow_wrappers",
    "optimization_pattern_search_wrapper": "designopt.point.workflow_wrappers",
    "optimize_performance_score": "designopt.point.workflow_mapping",
    "optimize_quantities_of_interest": "designopt.point.workflow_mapping",
    "solve": "designopt.point.workflow_dispatch",
    "describe_solver": "designopt.point.workflow_dispatch",
    "list_solvers": "designopt.point.workflow_dispatch",
}


def __getattr__(name: str) -> object:
    """Load a public numerical or plotting export only when requested.

    Import the owning module for a requested public export and cache the exported value.
    Importing modules only when needed is lazy loading. Later requests reuse the same public
    binding.

    The cache stores the imported value for later requests.
    A public binding is the package name referring to that value.
    """
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include public names that load only when requested in interactive discovery.

    Combine already loaded names with export names that load only when requested. This deferred
    importing is lazy loading.
    Interactive discovery can therefore show public names before their modules are imported.

    Interactive discovery means listing available names, for example with Python dir().
    """
    return sorted(set(globals()) | set(_EXPORT_MODULES))


__all__: list[str] = [
    "ActiveSetOptions",
    "AnimationController",
    "AnimationOptions",
    "AugmentedLagrangianIteration",
    "AugmentedLagrangianOptions",
    "BacktrackingOptions",
    "BayesianOptimizationResult",
    "BayesianOptions",
    "Bounds",
    "CoefficientProbeOptions",
    "ConstrainedOptimizationResult",
    "ConstraintLogger",
    "ConstraintValues",
    "CovarianceMatrixAdaptationIteration",
    "CovarianceMatrixAdaptationOptions",
    "DifferentialEvolutionOptions",
    "EvaluationBudget",
    "EvaluationBudgetExceededError",
    "EvaluationOptions",
    "FeasibleStartOptions",
    "GaussNewtonIteration",
    "GaussNewtonOptions",
    "GaussianProcess",
    "GaussianProcessPrediction",
    "GeneticAlgorithmOptions",
    "GoldenSectionOptions",
    "GradientOptimizationResult",
    "LPBackendOptions",
    "LeastSquaresOptions",
    "LeastSquaresProblem",
    "LeastSquaresResult",
    "LevenbergMarquardtIteration",
    "LevenbergMarquardtOptions",
    "LimitedMemoryBFGSIteration",
    "LimitedMemoryBFGSOptions",
    "LineSearchResult",
    "LinearConstraints",
    "LinearProgram",
    "LinearProgrammingResult",
    "LocalOptions",
    "MappedOptimizationResult",
    "MmaOptions",
    "MmaSubproblemResult",
    "ModifiedNewtonOptions",
    "MultiobjectiveOptimizationResult",
    "NelderMeadIteration",
    "NelderMeadOptions",
    "NonlinearConstraints",
    "ObjectiveEvaluation",
    "ObjectiveEvaluator",
    "ObjectiveLogger",
    "OptimizationProblem",
    "OptimizationResult",
    "OptimizationStatus",
    "ParetoSearchOptions",
    "ParticleSwarmOptions",
    "PatternSearchOptions",
    "PatternSearchResult",
    "PenaltyIteration",
    "PenaltyOptions",
    "PlotOptions",
    "PlotResult",
    "PopulationOptimizationResult",
    "PopulationOptions",
    "PopulationState",
    "ProgressStyleOptions",
    "QuadraticProgram",
    "QuadraticProgrammingResult",
    "SamplingOptions",
    "SamplingResult",
    "ScalarizationOptions",
    "SequentialOptimizationResult",
    "SimplexOptions",
    "SliderOptions",
    "SlpOptions",
    "SolverSpec",
    "SqpOptions",
    "StationarityOptions",
    "TrustRegionIteration",
    "TrustRegionOptions",
    "absolute_move_limits",
    "animate_population",
    "arithmetic_crossover",
    "augmented_lagrangian",
    "backtracking_search",
    "bayesian_optimization",
    "bfgs_hessian_update",
    "bfgs_inverse_update",
    "boundary_mutation",
    "conjugate_gradient",
    "convergence_criterion_max_population_variance",
    "convergence_criterion_optimum_candidate_variance",
    "covariance_matrix_adaptation",
    "describe_solver",
    "differential_evolution",
    "evaluate_optimization_constraint",
    "expected_improvement",
    "finite_difference_gradient",
    "finite_difference_hessian",
    "finite_difference_jacobian",
    "fletcher_reeves_coefficient",
    "gauss_newton",
    "genetic_algorithm",
    "golden_section_search",
    "heuristic_crossover",
    "inverse_barrier",
    "inverse_fitness",
    "is_negligible_step",
    "levenberg_marquardt",
    "limited_memory_bfgs",
    "list_solvers",
    "logarithmic_barrier",
    "method_of_moving_asymptotes",
    "mma_subproblem",
    "modified_newton",
    "nelder_mead",
    "nondominated_mask",
    "nonlinear_constraint_violation",
    "normalize_constraint_matrix",
    "normalized_fitness",
    "objective_base_terms",
    "optimization_constrained_local_wrapper",
    "optimization_genetic_algorithm_wrapper",
    "optimization_linear_programming",
    "optimization_pareto_search_wrapper",
    "optimization_pattern_search_local_wrapper",
    "optimization_pattern_search_wrapper",
    "optimization_quadratic_programming",
    "optimize_performance_score",
    "optimize_quantities_of_interest",
    "pareto_search",
    "particle_swarm",
    "pattern_search",
    "penalty_barrier",
    "penalty_factor_update",
    "plot_bayesian",
    "plot_bayesian_progress_1d",
    "plot_constraint_optimization_progress",
    "plot_create_gif_video_slider",
    "plot_differential_evolution_progress",
    "plot_genetic_algorithm_progress",
    "plot_gradients",
    "plot_line_search",
    "plot_objective_value_progress_2d",
    "plot_objective_value_progress_nd",
    "plot_particle_swarm_progress",
    "plot_point_gradient_progress",
    "plot_point_line_search_progress",
    "plot_point_multiobjective_optimization_results",
    "plot_point_optimization_contour_2d",
    "plot_point_optimization_results",
    "plot_population",
    "plot_population_progress",
    "plot_results",
    "probability_of_improvement",
    "quasi_newton",
    "relative_move_limits",
    "roulette_wheel_selection",
    "sampling_optimization",
    "scalarize_linear",
    "scalarize_quadratic",
    "scalarize_worst_case",
    "scipy_differential_evolution",
    "scipy_minimize",
    "sequential_linear_programming",
    "sequential_quadratic_programming",
    "simplex",
    "solve",
    "solve_linear_program",
    "solve_quadratic_program",
    "squared_equality_penalty",
    "squared_inequality_penalty",
    "steepest_descent",
    "trust_region",
    "typed_program_to_problem",
    "uniform_mutation",
    "variable_exchange_crossover",
]
