//! Select a native or custom scalar solver for one bounded problem and run the workflow policies.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::logging::{ConstraintLog, ConstraintLogger, ObjectiveLog, ObjectiveLogger};
use super::policies::{
    self, Observations, ObservedConstraints, ObservedObjective, ShiftedConstraints, Tightening,
    Witness,
};
use crate::accounting::{EvaluationBudget, EvaluationBudgetExceeded, EvaluationLedger};
use crate::basin_hopping::{BasinHoppingOptions, BasinHoppingResult, basin_hopping};
use crate::bayesian::{BayesianOptimizationResult, BayesianOptions, bayesian_optimization};
use crate::bobyqa::{BobyqaOptions, BobyqaResult, bobyqa};
use crate::cobyla::{CobylaOptions, CobylaResult, cobyla};
use crate::cobyqa::{CobyqaOptions, cobyqa_with_budget};
use crate::constrained::{
    AugmentedLagrangianOptions, ConstrainedCallbacks, ConstrainedOptimizationResult,
    ConstraintCallback, ConstraintResiduals, DEFAULT_CONSTRAINT_TOLERANCE, FeasibleStartOptions,
    FeasibleStartResult, MovingAsymptotesOptions, NonfiniteModelPolicy, NonlinearConstraints,
    SlpOptions, SqpOptions, augmented_lagrangian_with_callbacks, feasible_start,
    method_of_moving_asymptotes_with_callbacks, sequential_linear_programming_with_callbacks,
    sequential_quadratic_programming_with_callbacks,
};
use crate::dividing_rectangles::{
    DividingRectanglesOptions, DividingRectanglesResult, dividing_rectangles,
};
use crate::feasible_directions::{FeasibleDirectionsOptions, feasible_directions_with_callbacks};
use crate::filter_sqp::{FilterSqpOptions, filter_sqp_with_callbacks};
use crate::generalized_reduced_gradient::{
    GeneralizedReducedGradientOptions, generalized_reduced_gradient_with_callbacks,
};
use crate::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, GradientMethodHooks, GradientMethodOptions,
    GradientOptimizationResult, LocalOptions, ModifiedNewtonOptions, QuasiNewtonOptions,
    conjugate_gradient, gradient_method_with_constraints, modified_newton, quasi_newton,
    steepest_descent,
};
use crate::gradient_projection::{GradientProjectionOptions, gradient_projection_with_callbacks};
use crate::implicit_filtering::{
    ImplicitFilteringOptions, ImplicitFilteringResult, implicit_filtering_with_budget,
};
use crate::interior_point::{InteriorPointOptions, interior_point_with_callbacks};
use crate::interpolation::InterpolationResult;
use crate::lincoa::{LincoaOptions, LincoaResult, lincoa};
use crate::multistart::{MultistartOptions, MultistartResult, multistart};
use crate::nelder_mead::{NelderMeadOptions, NelderMeadResult, nelder_mead};
use crate::newuoa::{NewuoaOptions, NewuoaResult, newuoa};
use crate::nonlinear_branch_and_bound::{
    NonlinearBranchAndBoundOptions, NonlinearBranchAndBoundResult, nonlinear_branch_and_bound,
};
use crate::outer_approximation::{
    OuterApproximationOptions, OuterApproximationResult, outer_approximation,
};
use crate::population::{
    AntColonyOptions, ArtificialBeeColonyOptions, BruteForceOptions, ControlledRandomSearchOptions,
    CovarianceMatrixAdaptationOptions, DifferentialEvolutionOptions, DirectSamplingOptions,
    EschOptions, FeasiblePopulationCandidate, FeasiblePopulationResult, GeneticAlgorithmOptions,
    InfeasibleObjectiveEvaluation, LAZY_SAMPLING_WITH_POINTS, NaturalEvolutionStrategyOptions,
    ParetoSearchOptions, ParticleSwarmOptions, PopulationCallbacks, PopulationFeasibilityOptions,
    PopulationProblem, StochasticRankingEvolutionStrategyOptions, ant_colony,
    artificial_bee_colony, brute_force_sampling_with_callbacks, controlled_random_search,
    covariance_matrix_adaptation_with_domain, differential_evolution_with_domain, esch,
    genetic_algorithm_with_domain, natural_evolution_strategy, particle_swarm_with_domain,
    stochastic_ranking_evolution_strategy, validate_feasibility_options,
};
use crate::powell_conjugate_directions::{
    PowellConjugateDirectionsOptions, PowellConjugateDirectionsResult,
    powell_conjugate_directions_with_budget,
};
use crate::radial_basis_optimization::{
    RadialBasisIteration, RadialBasisOptions, radial_basis_optimization,
};
use crate::random_forest_optimization::{
    RandomForestIteration, RandomForestOptions, random_forest_optimization,
};
use crate::reduced_hessian_sqp::{ReducedHessianSqpOptions, reduced_hessian_sqp_with_callbacks};
use crate::sequential_model::SequentialModelResult;
use crate::simplicial_homology_global_optimization::{
    SimplicialHomologyOptions, SimplicialHomologyResult, simplicial_homology_global_optimization,
};
use crate::simulated_annealing::{
    SimulatedAnnealingOptions, SimulatedAnnealingResult, simulated_annealing,
};
use crate::spatial_branch_and_bound::{
    SpatialBranchAndBoundOptions, SpatialBranchAndBoundResult, spatial_branch_and_bound,
};
use crate::spectral_projected_gradient::{
    SpectralProjectedGradientOptions, SpectralProjectedGradientResult,
    spectral_projected_gradient_with_budget,
};
use crate::stogo::{StogoOptions, StogoResult, stogo};
use crate::subplex::{SubplexOptions, SubplexResult, subplex_with_budget};
use crate::tree_parzen_estimator::{
    TreeParzenEstimatorIteration, TreeParzenEstimatorOptions, tree_parzen_estimator,
};
use crate::truncated_newton::{
    TruncatedNewtonOptions, TruncatedNewtonResult, truncated_newton_with_budget,
};
use crate::trust_region::{
    TrustRegionOptions, TrustRegionResult, trust_region, trust_region_with_constraints,
};
use crate::trust_region_sqp::{TrustRegionSqpOptions, trust_region_sqp_with_callbacks};
use crate::uobyqa::{UobyqaOptions, UobyqaResult, uobyqa};
use crate::{
    ConstrainedPatternSearchOptions, ConstrainedPatternSearchResult, EvaluationCounts,
    EvaluationOptions, LimitedMemoryBfgsOptions, Objective, OptimizationResult, OptimizationStatus,
    PatternSearchResult, PointBounds, limited_memory_bfgs, limited_memory_bfgs_with_constraints,
    pattern_search, pattern_search_with_constraints,
};

/// A bounded scalar problem for `solve`: objective, optional residuals, bounds, starts, and budget.
///
/// The callbacks stay borrowed. `solve` wraps them for logging and counting and never replaces
/// them. An omitted constraint tolerance of the source is sized at its first evaluation, and the
/// source keeps that size after the solve.
pub struct PointProblem<'model, 'constraint> {
    /// Scalar objective. Callback errors propagate unchanged.
    pub objective: &'model mut dyn Objective,
    /// Optional residuals with their tolerances and nonfinite policy.
    /// [`NonlinearConstraints::from_linear`] preserves explicit affine rows for LINCOA.
    pub constraints: Option<&'model mut NonlinearConstraints<'constraint>>,
    /// Design bounds. Population, sampling, direct search, MMA, Bayesian and sequential model solvers
    /// need finite bounds.
    pub bounds: PointBounds,
    /// Zero or more start rows, one design per row. Local solvers and CMA-ES require exactly one row.
    pub initial_design: Array2<f64>,
    /// Distinct zero-based integer coordinates. The solver must support integer designs.
    pub integer_variables: Vec<usize>,
    /// Total objective-plus-constraint callback rows of the whole solve, all phases and policy
    /// checks included.
    pub evaluation_budget: EvaluationBudget,
}

impl<'model, 'constraint> PointProblem<'model, 'constraint> {
    /// Bind an objective, bounds, and one start design, without constraints or integer coordinates.
    ///
    /// The budget is unlimited. Set the public fields to add constraints, integer coordinates,
    /// more start rows, or a budget.
    pub fn new(
        objective: &'model mut dyn Objective,
        bounds: PointBounds,
        initial_point: ArrayView1<'_, f64>,
    ) -> Self {
        Self {
            objective,
            constraints: None,
            bounds,
            initial_design: initial_point.to_owned().insert_axis(Axis(0)),
            integer_variables: Vec::new(),
            evaluation_budget: EvaluationBudget::default(),
        }
    }
}

/// Population solver options with the domain policies and the seed of its random stream.
#[derive(Clone, Debug)]
pub struct PopulationSolver<O> {
    /// Options of the population method.
    pub options: O,
    /// Constraint cap, integer projection, and infeasible-population policies.
    pub feasibility: PopulationFeasibilityOptions,
    /// Seed of the `ChaCha8Rng` stream. Default: `0`.
    pub seed: u64,
}

impl<O: Default> Default for PopulationSolver<O> {
    /// Use the default options of the method, default domain policies, and seed 0.
    fn default() -> Self {
        Self {
            options: O::default(),
            feasibility: PopulationFeasibilityOptions::default(),
            seed: 0,
        }
    }
}

/// Direct sampling options with explicit sample points, domain policies, and a seed.
#[derive(Clone, Debug, Default)]
pub struct SamplingSolver {
    /// Sample budget, batch size, objective threshold, and history controls.
    /// `initial_designs` must stay `None`: `solve` sets it to the start rows of the problem.
    pub options: BruteForceOptions,
    /// Treatment of explicit points outside the box.
    pub direct: DirectSamplingOptions,
    /// Constraint cap, integer projection, and infeasible-population policies.
    pub feasibility: PopulationFeasibilityOptions,
    /// Explicit sample rows. When set, they replace the start rows. Default: `None`.
    pub points: Option<Array2<f64>>,
    /// Seed of the `ChaCha8Rng` stream of generated samples. Default: `0`.
    pub seed: u64,
}

/// Bayesian optimization options and the seed of its random stream.
///
/// `solve` passes no `BayesianCallbacks`. A caller who needs a callback calls
/// [`bayesian_optimization_with_callbacks`](crate::bayesian::bayesian_optimization_with_callbacks)
/// directly or wraps it in a [`CustomSolver`].
#[derive(Clone, Debug, Default)]
pub struct BayesianSolver {
    /// Options of the run. `evaluation_ledger` must stay `None`: `solve` owns the budget.
    pub options: BayesianOptions,
    /// Seed of the `ChaCha8Rng` stream. Default: `0`.
    pub seed: u64,
}

/// Pareto search options with domain policies and a seed, for the mapped Pareto workflow.
#[derive(Clone, Debug, Default)]
pub struct ParetoSolver {
    /// Population, archive, budget, and hypervolume-target controls.
    pub options: ParetoSearchOptions,
    /// Constraint cap, integer projection, and infeasible-population policies.
    pub feasibility: PopulationFeasibilityOptions,
    /// Seed of the `ChaCha8Rng` stream. Default: `0`.
    pub seed: u64,
}

impl ParetoSolver {
    /// Return the solver name `"pareto-search"`.
    pub const fn as_str(&self) -> &'static str {
        "pareto-search"
    }
}

/// Options of a gradient-method phase of `solve`: the method options and the merit policy.
///
/// With problem constraints, the phase runs the `_with_constraints` entry point of the method with
/// `evaluation`. Without constraints, every constraint term is zero, so the merit equals the
/// objective, and the phase runs the plain entry point. Custom derivatives, hooks, and line
/// searches stay reachable through `SolverSelection::Custom`.
#[derive(Clone, Debug, Default)]
pub struct GradientSolver<O> {
    /// Native options of the method. `max_evaluations` caps objective plus constraint rows.
    pub options: O,
    /// Merit policy applied to the residuals of the problem constraints.
    pub evaluation: EvaluationOptions,
}

/// Select one native scalar solver with its options.
///
/// Every variant is a scalar solver, so every variant can also refine
/// ([`WorkflowOptions::refinement`]). Each variant states its name ([`PointSolver::as_str`]).
#[derive(Clone, Debug)]
pub enum PointSolver {
    /// Convex mixed-integer branching, `"nonlinear-branch-and-bound"`.
    NonlinearBranchAndBound(NonlinearBranchAndBoundOptions),
    /// Outer approximation, `"outer-approximation"`.
    OuterApproximation(OuterApproximationOptions),
    /// Spatial branching, `"spatial-branch-and-bound"`.
    SpatialBranchAndBound(SpatialBranchAndBoundOptions),
    /// Dividing rectangles, `"dividing-rectangles"`.
    DividingRectangles(DividingRectanglesOptions),
    /// Simplicial homology global optimization, `"simplicial-homology"`.
    SimplicialHomology(SimplicialHomologyOptions),
    /// Radial basis interpolation search, `"radial-basis"`.
    RadialBasis(RadialBasisOptions),
    /// Tree-structured Parzen estimator, `"tree-parzen"`.
    TreeParzenEstimator(TreeParzenEstimatorOptions),
    /// Random forest search, `"random-forest"`.
    RandomForest(RandomForestOptions),
    /// Simulated annealing, `"simulated-annealing"`.
    SimulatedAnnealing(SimulatedAnnealingOptions),
    /// StoGO box search, `"stogo"`.
    Stogo(StogoOptions),
    /// Basin hopping, `"basin-hopping"`.
    BasinHopping(BasinHoppingOptions),
    /// Multistart, `"multistart"`.
    Multistart(MultistartOptions),
    /// Cauchy mutation and elitist selection, `"esch"`.
    Esch(PopulationSolver<EschOptions>),
    /// Controlled random search, `"controlled-random-search"`.
    ControlledRandomSearch(PopulationSolver<ControlledRandomSearchOptions>),
    /// Stochastic ranking evolution strategy, `"stochastic-ranking-evolution-strategy"`.
    StochasticRankingEvolutionStrategy(PopulationSolver<StochasticRankingEvolutionStrategyOptions>),
    /// Natural evolution strategy, `"natural-evolution-strategy"`.
    NaturalEvolutionStrategy(PopulationSolver<NaturalEvolutionStrategyOptions>),
    /// Artificial bee colony, `"artificial-bee-colony"`.
    ArtificialBeeColony(PopulationSolver<ArtificialBeeColonyOptions>),
    /// Continuous ant colony, `"ant-colony"`.
    AntColony(PopulationSolver<AntColonyOptions>),
    /// Sequential quadratic programming, `"sqp"`. Default. Without constraints it solves the
    /// bound-only model.
    Sqp(SqpOptions),
    /// Sequential linear programming, `"slp"`. It needs at least one nonlinear constraint.
    Slp(SlpOptions),
    /// Augmented Lagrangian, `"augmented-lagrangian"`. It needs at least one nonlinear constraint.
    AugmentedLagrangian(AugmentedLagrangianOptions),
    /// Method of moving asymptotes, `"mma"`. It needs finite bounds and a nonlinear constraint.
    MovingAsymptotes(MovingAsymptotesOptions),
    /// Feasible directions from a feasible start with inequalities only, `"feasible-directions"`.
    FeasibleDirections(FeasibleDirectionsOptions),
    /// Primal-dual interior point with a logarithmic barrier, `"interior-point"`.
    InteriorPoint(InteriorPointOptions),
    /// Trust-region sequential quadratic programming with normal and tangential steps, `"trust-region-sqp"`.
    TrustRegionSqp(TrustRegionSqpOptions),
    /// Filter acceptance by constraint violation or objective improvement, `"filter-sqp"`.
    FilterSqp(FilterSqpOptions),
    /// Reduced-Hessian sequential quadratic programming with a dense working basis, `"reduced-hessian-sqp"`.
    ReducedHessianSqp(ReducedHessianSqpOptions),
    /// Generalized reduced gradient with Newton restoration, `"generalized-reduced-gradient"`.
    GeneralizedReducedGradient(GeneralizedReducedGradientOptions),
    /// Constrained quadratic approximation without derivatives, `"cobyqa"`.
    Cobyqa(CobyqaOptions),
    /// Gradient projection with active-set restoration, `"gradient-projection"`.
    GradientProjection(GradientProjectionOptions),
    /// Coordinate pattern search, `"pattern-search"`. Without constraints it runs the box-only search.
    PatternSearch(ConstrainedPatternSearchOptions),
    /// Bounded Nelder-Mead simplex, `"nelder-mead"`.
    NelderMead(NelderMeadOptions),
    /// Projected Newton steps from Hessian-vector products, `"truncated-newton"`.
    TruncatedNewton(GradientSolver<TruncatedNewtonOptions>),
    /// Spectral projected gradient with nonmonotone search, `"spectral-projected-gradient"`.
    SpectralProjectedGradient(GradientSolver<SpectralProjectedGradientOptions>),
    /// Powell searches along conjugate directions, `"powell-conjugate-directions"`.
    PowellConjugateDirections(PowellConjugateDirectionsOptions),
    /// Nelder-Mead searches in adaptive subspaces, `"subplex"`.
    Subplex(SubplexOptions),
    /// Linear models with a two-stage constraint step, `"cobyla"`.
    Cobyla(CobylaOptions),
    /// Full quadratic interpolation without bounds, `"uobyqa"`.
    Uobyqa(UobyqaOptions),
    /// Minimum-change quadratic interpolation without bounds, `"newuoa"`.
    Newuoa(NewuoaOptions),
    /// Quadratic interpolation with box bounds, `"bobyqa"`.
    Bobyqa(BobyqaOptions),
    /// Quadratic interpolation with linear constraints, `"lincoa"`.
    Lincoa(LincoaOptions),
    /// Stencil search at decreasing scales, `"implicit-filtering"`.
    ImplicitFiltering(ImplicitFilteringOptions),
    /// Differential evolution, `"differential-evolution"`.
    DifferentialEvolution(PopulationSolver<DifferentialEvolutionOptions>),
    /// Particle swarm, `"particle-swarm"`.
    ParticleSwarm(PopulationSolver<ParticleSwarmOptions>),
    /// Genetic algorithm, `"genetic-algorithm"`.
    GeneticAlgorithm(PopulationSolver<GeneticAlgorithmOptions>),
    /// Covariance matrix adaptation evolution strategy (CMA-ES), `"covariance-matrix-adaptation"`.
    /// Start row 0 is its initial mean.
    CovarianceMatrixAdaptation(PopulationSolver<CovarianceMatrixAdaptationOptions>),
    /// Direct sampling, `"sampling"`.
    Sampling(SamplingSolver),
    /// Gaussian-process Bayesian optimization, `"bayesian"`. It needs finite bounds and
    /// continuous variables, and takes zero or more start rows, at most `initial_evaluations`.
    Bayesian(BayesianSolver),
    /// Projected steepest descent, `"steepest-descent"`, on the merit of its policy.
    SteepestDescent(GradientSolver<LocalOptions>),
    /// Nonlinear conjugate gradient, `"conjugate-gradient"`, with [`ConjugateGradientOptions`].
    ConjugateGradient(GradientSolver<ConjugateGradientOptions>),
    /// Dense inverse BFGS quasi-Newton, `"quasi-newton"`.
    QuasiNewton(GradientSolver<QuasiNewtonOptions>),
    /// Modified Newton with numerical Hessians, `"modified-newton"`.
    ModifiedNewton(GradientSolver<ModifiedNewtonOptions>),
    /// Projected limited-memory BFGS, `"limited-memory-bfgs"`.
    LimitedMemoryBfgs(GradientSolver<LimitedMemoryBfgsOptions>),
    /// Truncated-Newton trust region, `"trust-region"`.
    TrustRegion(GradientSolver<TrustRegionOptions>),
}

impl Default for PointSolver {
    /// Use SQP with `SqpOptions::default()`.
    fn default() -> Self {
        Self::Sqp(SqpOptions::default())
    }
}

impl PointSolver {
    /// Return the solver name, for example `"sqp"`.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Sqp(_) => "sqp",
            Self::Slp(_) => "slp",
            Self::AugmentedLagrangian(_) => "augmented-lagrangian",
            Self::MovingAsymptotes(_) => "mma",
            Self::FeasibleDirections(_) => "feasible-directions",
            Self::InteriorPoint(_) => "interior-point",
            Self::TrustRegionSqp(_) => "trust-region-sqp",
            Self::FilterSqp(_) => "filter-sqp",
            Self::ReducedHessianSqp(_) => "reduced-hessian-sqp",
            Self::GeneralizedReducedGradient(_) => "generalized-reduced-gradient",
            Self::Cobyqa(_) => "cobyqa",
            Self::GradientProjection(_) => "gradient-projection",
            Self::PatternSearch(_) => "pattern-search",
            Self::NelderMead(_) => "nelder-mead",
            Self::TruncatedNewton(_) => "truncated-newton",
            Self::SpectralProjectedGradient(_) => "spectral-projected-gradient",
            Self::PowellConjugateDirections(_) => "powell-conjugate-directions",
            Self::Subplex(_) => "subplex",
            Self::Cobyla(_) => "cobyla",
            Self::Uobyqa(_) => "uobyqa",
            Self::Newuoa(_) => "newuoa",
            Self::Bobyqa(_) => "bobyqa",
            Self::Lincoa(_) => "lincoa",
            Self::ImplicitFiltering(_) => "implicit-filtering",
            Self::DifferentialEvolution(_) => "differential-evolution",
            Self::ParticleSwarm(_) => "particle-swarm",
            Self::GeneticAlgorithm(_) => "genetic-algorithm",
            Self::CovarianceMatrixAdaptation(_) => "covariance-matrix-adaptation",
            Self::Sampling(_) => "sampling",
            Self::NonlinearBranchAndBound(_) => "nonlinear-branch-and-bound",
            Self::OuterApproximation(_) => "outer-approximation",
            Self::SpatialBranchAndBound(_) => "spatial-branch-and-bound",
            Self::DividingRectangles(_) => "dividing-rectangles",
            Self::SimplicialHomology(_) => "simplicial-homology",
            Self::RadialBasis(_) => "radial-basis",
            Self::TreeParzenEstimator(_) => "tree-parzen",
            Self::RandomForest(_) => "random-forest",
            Self::SimulatedAnnealing(_) => "simulated-annealing",
            Self::Stogo(_) => "stogo",
            Self::BasinHopping(_) => "basin-hopping",
            Self::Multistart(_) => "multistart",
            Self::Esch(_) => "esch",
            Self::ControlledRandomSearch(_) => "controlled-random-search",
            Self::StochasticRankingEvolutionStrategy(_) => "stochastic-ranking-evolution-strategy",
            Self::NaturalEvolutionStrategy(_) => "natural-evolution-strategy",
            Self::ArtificialBeeColony(_) => "artificial-bee-colony",
            Self::AntColony(_) => "ant-colony",
            Self::Bayesian(_) => "bayesian",
            Self::SteepestDescent(_) => "steepest-descent",
            Self::ConjugateGradient(_) => "conjugate-gradient",
            Self::QuasiNewton(_) => "quasi-newton",
            Self::ModifiedNewton(_) => "modified-newton",
            Self::LimitedMemoryBfgs(_) => "limited-memory-bfgs",
            Self::TrustRegion(_) => "trust-region",
        }
    }

    /// Return the solver that a name selects, with default options and seed 0, or `None`.
    ///
    /// Names follow `as_str` and match under the choice-name rule of
    /// [`designopt_core::choice_names`]; no alias applies. A gradient method gets the default
    /// policy, which adds no constraint term.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(
            match designopt_core::choice!(
                name,
                [
                    "sqp",
                    "slp",
                    "augmented-lagrangian",
                    "mma",
                    "pattern-search",
                    "nelder-mead",
                    "feasible-directions",
                    "interior-point",
                    "trust-region-sqp",
                    "filter-sqp",
                    "reduced-hessian-sqp",
                    "generalized-reduced-gradient",
                    "cobyqa",
                    "gradient-projection",
                    "truncated-newton",
                    "spectral-projected-gradient",
                    "powell-conjugate-directions",
                    "subplex",
                    "cobyla",
                    "uobyqa",
                    "newuoa",
                    "bobyqa",
                    "lincoa",
                    "implicit-filtering",
                    "differential-evolution",
                    "particle-swarm",
                    "genetic-algorithm",
                    "covariance-matrix-adaptation",
                    "sampling",
                    "nonlinear-branch-and-bound",
                    "outer-approximation",
                    "spatial-branch-and-bound",
                    "dividing-rectangles",
                    "simplicial-homology",
                    "radial-basis",
                    "tree-parzen",
                    "random-forest",
                    "simulated-annealing",
                    "basin-hopping",
                    "stogo",
                    "esch",
                    "multistart",
                    "controlled-random-search",
                    "stochastic-ranking-evolution-strategy",
                    "natural-evolution-strategy",
                    "artificial-bee-colony",
                    "ant-colony",
                    "bayesian",
                    "steepest-descent",
                    "conjugate-gradient",
                    "quasi-newton",
                    "modified-newton",
                    "limited-memory-bfgs",
                    "trust-region"
                ]
            ) {
                Some("sqp") => Self::Sqp(SqpOptions::default()),
                Some("slp") => Self::Slp(SlpOptions::default()),
                Some("augmented-lagrangian") => {
                    Self::AugmentedLagrangian(AugmentedLagrangianOptions::default())
                }
                Some("mma") => Self::MovingAsymptotes(MovingAsymptotesOptions::default()),
                Some("feasible-directions") => {
                    Self::FeasibleDirections(FeasibleDirectionsOptions::default())
                }
                Some("interior-point") => Self::InteriorPoint(InteriorPointOptions::default()),
                Some("trust-region-sqp") => Self::TrustRegionSqp(TrustRegionSqpOptions::default()),
                Some("filter-sqp") => Self::FilterSqp(FilterSqpOptions::default()),
                Some("reduced-hessian-sqp") => {
                    Self::ReducedHessianSqp(ReducedHessianSqpOptions::default())
                }
                Some("generalized-reduced-gradient") => {
                    Self::GeneralizedReducedGradient(GeneralizedReducedGradientOptions::default())
                }
                Some("cobyqa") => Self::Cobyqa(CobyqaOptions::default()),
                Some("gradient-projection") => {
                    Self::GradientProjection(GradientProjectionOptions::default())
                }
                Some("pattern-search") => {
                    Self::PatternSearch(ConstrainedPatternSearchOptions::default())
                }
                Some("nelder-mead") => Self::NelderMead(NelderMeadOptions::default()),
                Some("truncated-newton") => Self::TruncatedNewton(GradientSolver::default()),
                Some("spectral-projected-gradient") => {
                    Self::SpectralProjectedGradient(GradientSolver::default())
                }
                Some("powell-conjugate-directions") => {
                    Self::PowellConjugateDirections(PowellConjugateDirectionsOptions::default())
                }
                Some("subplex") => Self::Subplex(SubplexOptions::default()),
                Some("cobyla") => Self::Cobyla(Default::default()),
                Some("uobyqa") => Self::Uobyqa(Default::default()),
                Some("newuoa") => Self::Newuoa(Default::default()),
                Some("bobyqa") => Self::Bobyqa(Default::default()),
                Some("lincoa") => Self::Lincoa(Default::default()),
                Some("implicit-filtering") => {
                    Self::ImplicitFiltering(ImplicitFilteringOptions::default())
                }
                Some("differential-evolution") => {
                    Self::DifferentialEvolution(PopulationSolver::default())
                }
                Some("particle-swarm") => Self::ParticleSwarm(PopulationSolver::default()),
                Some("genetic-algorithm") => Self::GeneticAlgorithm(PopulationSolver::default()),
                Some("covariance-matrix-adaptation") => {
                    Self::CovarianceMatrixAdaptation(PopulationSolver::default())
                }
                Some("sampling") => Self::Sampling(SamplingSolver::default()),
                Some("nonlinear-branch-and-bound") => {
                    Self::NonlinearBranchAndBound(Default::default())
                }
                Some("outer-approximation") => Self::OuterApproximation(Default::default()),
                Some("spatial-branch-and-bound") => Self::SpatialBranchAndBound(Default::default()),
                Some("dividing-rectangles") => Self::DividingRectangles(Default::default()),
                Some("simplicial-homology") => Self::SimplicialHomology(Default::default()),
                Some("radial-basis") => Self::RadialBasis(Default::default()),
                Some("tree-parzen") => Self::TreeParzenEstimator(Default::default()),
                Some("random-forest") => Self::RandomForest(Default::default()),
                Some("simulated-annealing") => Self::SimulatedAnnealing(Default::default()),
                Some("basin-hopping") => Self::BasinHopping(Default::default()),
                Some("stogo") => Self::Stogo(Default::default()),
                Some("esch") => Self::Esch(Default::default()),
                Some("multistart") => Self::Multistart(Default::default()),
                Some("controlled-random-search") => {
                    Self::ControlledRandomSearch(Default::default())
                }
                Some("stochastic-ranking-evolution-strategy") => {
                    Self::StochasticRankingEvolutionStrategy(Default::default())
                }
                Some("natural-evolution-strategy") => {
                    Self::NaturalEvolutionStrategy(Default::default())
                }
                Some("artificial-bee-colony") => Self::ArtificialBeeColony(Default::default()),
                Some("ant-colony") => Self::AntColony(Default::default()),
                Some("bayesian") => Self::Bayesian(BayesianSolver::default()),
                Some("steepest-descent") => Self::SteepestDescent(GradientSolver::default()),
                Some("conjugate-gradient") => Self::ConjugateGradient(GradientSolver::default()),
                Some("quasi-newton") => Self::QuasiNewton(GradientSolver::default()),
                Some("modified-newton") => Self::ModifiedNewton(GradientSolver::default()),
                Some("limited-memory-bfgs") => Self::LimitedMemoryBfgs(GradientSolver::default()),
                Some("trust-region") => Self::TrustRegion(GradientSolver::default()),
                _ => return None,
            },
        )
    }

    /// Return true for a solver that starts from exactly one design: for example, CMA-ES.
    fn needs_one_start(&self) -> bool {
        !matches!(
            self,
            Self::DifferentialEvolution(_)
                | Self::ParticleSwarm(_)
                | Self::GeneticAlgorithm(_)
                | Self::Sampling(_)
                | Self::Bayesian(_)
                | Self::SimplicialHomology(_)
                | Self::RadialBasis(_)
                | Self::TreeParzenEstimator(_)
                | Self::RandomForest(_)
                | Self::DividingRectangles(_)
                | Self::Multistart(_)
                | Self::Esch(_)
                | Self::ControlledRandomSearch(_)
                | Self::StochasticRankingEvolutionStrategy(_)
                | Self::ArtificialBeeColony(_)
                | Self::AntColony(_)
        )
    }

    /// Return true for a solver that accepts integer coordinates.
    fn accepts_integer_variables(&self) -> bool {
        matches!(
            self,
            Self::DifferentialEvolution(_)
                | Self::ParticleSwarm(_)
                | Self::GeneticAlgorithm(_)
                | Self::Sampling(_)
                | Self::Esch(_)
                | Self::ControlledRandomSearch(_)
                | Self::TreeParzenEstimator(_)
                | Self::RandomForest(_)
                | Self::NonlinearBranchAndBound(_)
                | Self::OuterApproximation(_)
                | Self::SpatialBranchAndBound(_)
                | Self::ArtificialBeeColony(_)
        )
    }

    /// Check the solver choice against one problem before any callback.
    ///
    /// Inputs: the problem and its number of start rows (one for a refinement phase).
    /// Errors (`InvalidInput`): see `# Errors` of [`solve`]. The workflow always
    /// runs the domain form of a population solver, so this check also rejects the option values
    /// that the domain form always rejects, with its messages; otherwise a refinement phase would
    /// reject them only after the search phase had called the model.
    pub(crate) fn check(&self, problem: &PointProblem<'_, '_>, start_rows: usize) -> Result<()> {
        let name = self.as_str();
        if self.needs_one_start() && start_rows != 1 {
            return input_error(format!("{name} requires one initial design"));
        }
        if !problem.integer_variables.is_empty() && !self.accepts_integer_variables() {
            return input_error(format!("{name} does not support integer_variables"));
        }
        if matches!(
            self,
            Self::NonlinearBranchAndBound(_) | Self::OuterApproximation(_)
        ) && problem.integer_variables.is_empty()
        {
            return input_error(format!("{name} requires integer_variables"));
        }
        let needs_constraints = matches!(
            self,
            Self::Slp(_) | Self::AugmentedLagrangian(_) | Self::MovingAsymptotes(_)
        );
        if needs_constraints && problem.constraints.is_none() {
            return input_error(format!("{name} requires at least one nonlinear constraint"));
        }
        let needs_finite_bounds = !matches!(
            self,
            Self::NonlinearBranchAndBound(_)
                | Self::OuterApproximation(_)
                | Self::Sqp(_)
                | Self::Slp(_)
                | Self::AugmentedLagrangian(_)
                | Self::SteepestDescent(_)
                | Self::ConjugateGradient(_)
                | Self::QuasiNewton(_)
                | Self::ModifiedNewton(_)
                | Self::LimitedMemoryBfgs(_)
                | Self::TrustRegion(_)
                | Self::TruncatedNewton(_)
                | Self::SpectralProjectedGradient(_)
                | Self::FeasibleDirections(_)
                | Self::InteriorPoint(_)
                | Self::TrustRegionSqp(_)
                | Self::FilterSqp(_)
                | Self::ReducedHessianSqp(_)
                | Self::GeneralizedReducedGradient(_)
                | Self::Cobyqa(_)
                | Self::GradientProjection(_)
                | Self::Cobyla(_)
                | Self::Uobyqa(_)
                | Self::Newuoa(_)
                | Self::Lincoa(_)
                | Self::BasinHopping(_)
        );
        let bounds = &problem.bounds;
        if needs_finite_bounds
            && bounds
                .lower()
                .iter()
                .chain(bounds.upper())
                .any(|value| !value.is_finite())
        {
            return input_error(format!("{name} requires finite bounds"));
        }
        match self {
            Self::Stogo(options) => crate::stogo::validate_problem(problem, options)?,
            Self::Bobyqa(options) => crate::bobyqa::validate_problem(problem, options)?,
            Self::Lincoa(options) => crate::lincoa::validate_problem(problem, options)?,
            Self::Cobyla(options) => crate::cobyla::validate_problem(problem, options)?,
            Self::Uobyqa(options) => crate::uobyqa::validate_problem(problem, options)?,
            Self::Newuoa(options) => crate::newuoa::validate_problem(problem, options)?,
            _ => self.check_options()?,
        }
        let initial_count = match self {
            Self::Esch(solver) => Some(solver.options.population_size),
            Self::RadialBasis(options) => {
                crate::sequential_model::validate_batch(
                    "candidate_count",
                    options.candidate_count,
                    bounds.dimension(),
                )?;
                Some(options.initial_evaluations)
            }
            Self::RandomForest(options) => {
                crate::sequential_model::validate_batch(
                    "random_candidates",
                    options.random_candidates,
                    bounds.dimension(),
                )?;
                Some(options.initial_evaluations)
            }
            Self::TreeParzenEstimator(options) => {
                crate::sequential_model::validate_batch(
                    "n_candidates",
                    options.n_candidates,
                    bounds.dimension(),
                )?;
                crate::parzen::validate_parzen_bounds(
                    &bounds.finite_box()?,
                    &problem.integer_variables,
                )?;
                Some(options.n_startup)
            }
            _ => None,
        };
        if initial_count.is_some_and(|count| start_rows > count) {
            return input_error(format!(
                "{name} requires all starts to fit the initial batch"
            ));
        }
        // Without explicit points, the start rows become the initial samples.
        if let Self::Sampling(solver) = self
            && solver.points.is_none()
            && start_rows > solver.options.max_evaluations
        {
            return input_error(
                "initial rows must fit the population and match the box dimension".into(),
            );
        }
        // Bayesian optimization has no rejected-design state.
        if matches!(self, Self::Bayesian(_))
            && problem
                .constraints
                .as_ref()
                .is_some_and(|source| source.nonfinite_policy == NonfiniteModelPolicy::Reject)
        {
            return input_error("bayesian_optimization requires finite model values".into());
        }
        Ok(())
    }

    /// Validate solver settings before an outer search has selected a start or built a subproblem.
    pub(crate) fn check_options(&self) -> Result<()> {
        let name = self.as_str();
        let owned = |field: &str| {
            input_error(format!(
                "{name} options must not carry {field}; solve owns it"
            ))
        };
        match self {
            Self::NonlinearBranchAndBound(options) => options.validate(),
            Self::OuterApproximation(options) => options.validate(),
            Self::SpatialBranchAndBound(options) => options.validate(),
            Self::DividingRectangles(options) => options.validate(),
            Self::SimplicialHomology(options) => options.validate(),
            Self::RadialBasis(options) => options.validate(),
            Self::TreeParzenEstimator(options) => options.validate(),
            Self::RandomForest(options) => options.validate(),
            Self::SimulatedAnnealing(options) => options.validate(),
            Self::BasinHopping(options) => options.validate(),
            Self::Multistart(options) => options.validate(),
            Self::Stogo(options) => options.validate(),
            Self::Esch(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                crate::population::esch::validate_feasibility(&solver.feasibility)?;
                solver.options.validate()
            }
            Self::ControlledRandomSearch(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
                    || solver.feasibility.reuse_equal_designs
                {
                    return input_error(format!(
                        "{name} needs an original objective for each trial"
                    ));
                }
                solver.options.validate()
            }
            Self::StochasticRankingEvolutionStrategy(solver) => {
                if solver.options.population.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, false)?;
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
                    return input_error(format!(
                        "{name} needs an original objective for each trial"
                    ));
                }
                solver.options.validate()
            }
            Self::NaturalEvolutionStrategy(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
                    return input_error(format!(
                        "{name} needs an original objective for each trial"
                    ));
                }
                solver.options.validate()
            }
            Self::ArtificialBeeColony(solver) => {
                if solver.options.population.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
                    || solver.feasibility.reuse_equal_designs
                {
                    return input_error(format!(
                        "{name} needs an original objective for each trial"
                    ));
                }
                solver.options.validate()
            }
            Self::AntColony(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
                    || solver.feasibility.reuse_equal_designs
                {
                    return input_error(format!(
                        "{name} needs an original objective for each trial"
                    ));
                }
                solver.options.validate()
            }
            Self::Sqp(options) => options.validate(),
            Self::Slp(options) => options.validate(),
            Self::AugmentedLagrangian(options) => options.validate(),
            Self::MovingAsymptotes(options) => options.validate(),
            Self::FeasibleDirections(options) => options.validate(),
            Self::InteriorPoint(options) => options.validate(),
            Self::TrustRegionSqp(options) => options.validate(),
            Self::FilterSqp(options) => options.validate(),
            Self::ReducedHessianSqp(options) => options.validate(),
            Self::GeneralizedReducedGradient(options) => options.validate(),
            Self::Cobyqa(options) => options.validate(),
            Self::GradientProjection(options) => options.validate(),
            Self::PatternSearch(options) => options.search.validate(),
            Self::NelderMead(options) => options.validate(),
            Self::TruncatedNewton(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::SpectralProjectedGradient(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::PowellConjugateDirections(options) => options.validate(),
            Self::Subplex(options) => options.validate(),
            Self::Cobyla(options) => options.validate(),
            Self::Uobyqa(options) => options.validate(),
            Self::Newuoa(options) => options.validate(),
            Self::Bobyqa(options) => options.validate(),
            Self::Lincoa(options) => options.validate(),
            Self::ImplicitFiltering(options) => options.validate(),
            Self::DifferentialEvolution(solver) => {
                if solver.options.population.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                // The domain form checks the feasibility options first, so they are checked first here.
                validate_feasibility_options(&solver.feasibility, true)?;
                solver.options.validate()
            }
            Self::ParticleSwarm(solver) => {
                if solver.options.population.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                solver.options.validate()
            }
            Self::GeneticAlgorithm(solver) => {
                if solver.options.population.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                solver.options.validate()?;
                // The domain genetic algorithm rejects both values whatever the box and the start.
                if solver.options.reuse_equal_designs {
                    return input_error(
                        "the domain genetic algorithm reads PopulationFeasibilityOptions::reuse_equal_designs, not GeneticAlgorithmOptions::reuse_equal_designs".into(),
                    );
                }
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
                    return input_error(
                        "the genetic algorithm needs finite objectives for selection; it cannot skip the objective at infeasible designs".into(),
                    );
                }
                Ok(())
            }
            Self::CovarianceMatrixAdaptation(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                validate_feasibility_options(&solver.feasibility, true)?;
                solver.options.validate()?;
                // The domain CMA-ES rejects this policy whatever the box and the start.
                if solver.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
                    return input_error(
                        "CMA-ES selects parents among finite objectives; it cannot skip the objective at infeasible designs".into(),
                    );
                }
                Ok(())
            }
            Self::Sampling(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                if solver.options.initial_designs.is_some() {
                    return owned("initial_designs");
                }
                // Direct sampling ranks feasible first only, so it rejects scalar-merit selection
                // and every merit term.
                validate_feasibility_options(&solver.feasibility, false)?;
                solver.options.validate()?;
                if solver.points.is_some() && solver.options.lazy_sampling {
                    return input_error(LAZY_SAMPLING_WITH_POINTS.into());
                }
                Ok(())
            }
            Self::Bayesian(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                solver.options.validate()
            }
            Self::SteepestDescent(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::ConjugateGradient(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::QuasiNewton(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::ModifiedNewton(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::LimitedMemoryBfgs(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
            Self::TrustRegion(solver) => {
                solver.options.validate()?;
                solver.evaluation.validate()
            }
        }
    }
}

/// Minimize the scalar objective of a problem with a caller's algorithm.
///
/// Implement this trait to run a method without a `PointSolver` variant, for example a
/// penalty/barrier method or a nested [`solve`] call with its own workflow options. A closure
/// `FnMut(&mut PointProblem) -> Result<SolveResult>` implements it.
///
/// [`solve`] counts the callback rows of a custom solver on its ledger and qualifies the returned
/// design: no query without an objective value; a design outside the bounds or the integer
/// lattice is infeasible without a query; the returned `final_constraints` decide under a finite
/// budget; one query decides at an unlimited budget. A converged infeasible design becomes
/// `Infeasible`; a denied query, or a denial that the solver swallowed, gives `MaxEvaluations`. A
/// denial error that the solver propagates is returned as an error.
pub trait CustomSolver {
    /// Minimize the scalar objective of `problem` and return the shared result envelope.
    ///
    /// `problem` holds counted callbacks of the enclosing solve and `evaluation_budget` holds the
    /// remaining rows. A budget denial is a callback error. `solve` replaces `counts` and
    /// qualifies the returned design, so the solver may leave `feasible` as `None`.
    fn solve(&mut self, problem: &mut PointProblem<'_, '_>) -> Result<SolveResult>;
}

impl<F> CustomSolver for F
where
    F: FnMut(&mut PointProblem<'_, '_>) -> Result<SolveResult>,
{
    /// Invoke the mutable closure with the counted problem.
    fn solve(&mut self, problem: &mut PointProblem<'_, '_>) -> Result<SolveResult> {
        self(problem)
    }
}

/// Choose a native solver variant or a caller's solver.
pub enum SolverSelection<'a> {
    /// A native solver with its options.
    Native(&'a PointSolver),
    /// A caller's solver. `solve` counts its callback rows and qualifies its returned design.
    Custom(&'a mut dyn CustomSolver),
}

/// Name the phase of a two-phase solve whose design the result returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnedPhase {
    /// The first solver, `"search"`.
    Search,
    /// The refinement solver, `"refinement"`.
    Refinement,
}

impl ReturnedPhase {
    /// Return the name of the phase: `"search"` or `"refinement"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Refinement => "refinement",
        }
    }

    /// Return the phase that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["search", "refinement"]) {
            Some("search") => Some(Self::Search),
            Some("refinement") => Some(Self::Refinement),
            _ => None,
        }
    }
}

/// Keep the native result record of the solver that produced a `SolveResult`.
#[derive(Clone, Debug)]
pub enum SolverDetails {
    /// Convex mixed-integer branching.
    NonlinearBranchAndBound(Box<NonlinearBranchAndBoundResult>),
    /// Outer approximation.
    OuterApproximation(Box<OuterApproximationResult>),
    /// Spatial branching.
    SpatialBranchAndBound(Box<SpatialBranchAndBoundResult>),
    /// Dividing rectangles.
    DividingRectangles(Box<DividingRectanglesResult>),
    /// Simplicial homology global optimization.
    SimplicialHomology(Box<SimplicialHomologyResult>),
    /// Radial basis interpolation search.
    RadialBasis(Box<SequentialModelResult<RadialBasisIteration>>),
    /// Tree-structured Parzen estimator.
    TreeParzenEstimator(Box<SequentialModelResult<TreeParzenEstimatorIteration>>),
    /// Random forest search.
    RandomForest(Box<SequentialModelResult<RandomForestIteration>>),
    /// Simulated annealing.
    SimulatedAnnealing(Box<SimulatedAnnealingResult>),
    /// StoGO box visits and local runs.
    Stogo(Box<StogoResult>),
    /// Basin hopping.
    BasinHopping(Box<BasinHoppingResult>),
    /// Multistart.
    Multistart(Box<MultistartResult>),
    /// SQP, SLP, augmented Lagrangian, or MMA.
    Constrained(Box<ConstrainedOptimizationResult>),
    /// Pattern search with nonlinear constraints.
    PatternSearch(Box<ConstrainedPatternSearchResult>),
    /// Box-only pattern search, for a problem without constraints.
    UnconstrainedPatternSearch(Box<PatternSearchResult>),
    /// Nelder-Mead simplex.
    NelderMead(Box<NelderMeadResult>),
    /// Projected Newton steps from Hessian-vector products.
    TruncatedNewton(Box<TruncatedNewtonResult>),
    /// Spectral projected gradient with nonmonotone search.
    SpectralProjectedGradient(Box<SpectralProjectedGradientResult>),
    /// Powell searches along conjugate directions.
    PowellConjugateDirections(Box<PowellConjugateDirectionsResult>),
    /// Nelder-Mead searches in adaptive subspaces.
    Subplex(Box<SubplexResult>),
    /// Linear models with a two-stage constraint step.
    Cobyla(Box<CobylaResult>),
    /// Full quadratic interpolation without bounds.
    Uobyqa(Box<UobyqaResult>),
    /// Minimum-change quadratic interpolation without bounds.
    Newuoa(Box<NewuoaResult>),
    /// Quadratic interpolation with box bounds.
    Bobyqa(Box<BobyqaResult>),
    /// Quadratic interpolation with linear constraints.
    Lincoa(Box<LincoaResult>),
    /// Stencil search at decreasing scales.
    ImplicitFiltering(Box<ImplicitFilteringResult>),
    /// DE, PSO, GA, CMA-ES, or direct sampling. Its `counts` are those of its own phase ledger.
    Population(Box<FeasiblePopulationResult>),
    /// Bayesian optimization. Its `counts` are those of its own phase ledger. The mapped workflows
    /// qualify a result with this record by its selected observation.
    Bayesian(Box<BayesianOptimizationResult>),
    /// Steepest descent, conjugate gradient, quasi-Newton, or modified Newton.
    Gradient(Box<GradientOptimizationResult>),
    /// Projected limited-memory BFGS.
    LimitedMemoryBfgs(Box<OptimizationResult>),
    /// Truncated-Newton trust region.
    TrustRegion(Box<TrustRegionResult>),
    /// A two-phase solve; the phases are in `search_result` and `refinement_result`.
    Sequential,
    /// A caller's solver without a native record.
    Custom,
}

/// Return one scalar solve: the returned design, its verdict, counts, logs, and phase results.
///
/// `Ok` means that the solver returned an outcome, not that it converged. Read `status` and
/// `success`. A returned earlier design (`BestFeasibleSelected`) carries no convergence certificate.
#[derive(Clone, Debug)]
pub struct SolveResult {
    /// Returned design; the first planned row when nothing was evaluated.
    pub point: Array1<f64>,
    /// Objective at `point`, or `None` when no design was evaluated.
    pub objective_value: Option<f64>,
    /// Status of the returned design after the workflow qualification.
    pub status: OptimizationStatus,
    /// Termination of the solver run, kept when a policy replaces or requalifies the design.
    pub solver_status: OptimizationStatus,
    /// True for convergence, a verified optimum or an objective threshold at a feasible design.
    pub success: bool,
    /// Domain and constraint verdict at `point`, or `None` when it is unavailable.
    pub feasible: Option<bool>,
    /// Largest raw excess (tolerance zero) of `point` over the requirements that its verdict
    /// reads, from the same evidence as `feasible`; `None` exactly when `feasible` is `None`.
    ///
    /// A native verdict copies the `constraint_violation` of the native record (`Some(0.0)` for an
    /// evaluated box-only pattern search). A check of the workflow (a custom solver, a
    /// best-feasible replacement, the final check of a two-phase solve, a re-check with
    /// `return_constraint_tolerance`, or the original-constraint query of a tightened phase) takes
    /// the largest of the bound excess `max(lower - x, x - upper, 0)`, the integer excess
    /// `|x - round(x)|` of the integer coordinates, and the raw residual excess of its evidence:
    /// the witness, the largest of the matching
    /// [verified observations](crate::workflow#qualification-of-returned-designs), or the query.
    /// A design outside the domain is judged without a query, so its value is then a lower bound
    /// of the full violation. `+inf` marks a rejected residual. With one shared tolerance `t`, a
    /// feasible design has `constraint_violation <= t`.
    pub constraint_violation: Option<f64>,
    /// Human-readable termination evidence.
    pub message: String,
    /// Iterations, generations, polls, or simplex updates of all phases.
    pub n_iterations: usize,
    /// Callback rows and batches of all phases and policy checks; derivative and subproblem
    /// counts of the solvers.
    pub counts: EvaluationCounts,
    /// Start design of the run (of the search phase in a two-phase solve).
    pub initial_point: Array1<f64>,
    /// Objective at `initial_point`, or `None` when it is unknown.
    pub initial_objective_value: Option<f64>,
    /// Residuals observed together with the objective at `point`, when the native record keeps them.
    /// A phase with `constraint_backoff` keeps the residuals of its tightened problem here.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Active objective threshold of the solver options, when one is set.
    pub objective_threshold: Option<f64>,
    /// Wall-clock seconds of the solve, callbacks included.
    pub elapsed_seconds: f64,
    /// Objective calls with `log_evaluations`, all phases in call order.
    pub objective_log: Option<ObjectiveLog>,
    /// Constraint calls with `log_evaluations`; `None` for a problem without constraints.
    pub constraint_log: Option<ConstraintLog>,
    /// Result of the first phase of a two-phase solve.
    pub search_result: Option<Box<SolveResult>>,
    /// Result of the refinement phase of a two-phase solve.
    pub refinement_result: Option<Box<SolveResult>>,
    /// Phase whose design this result returns, for a two-phase solve.
    pub returned_phase: Option<ReturnedPhase>,
    /// Feasible-start recovery of this phase (`WorkflowOptions::feasible_start`), or `None` when
    /// no recovery ran: without the option, without constraints or start rows, after a feasible
    /// start row, and at the top level of a two-phase solve (each phase keeps its own record).
    /// The record is recovery evidence, not a feasibility certificate of `point`.
    pub feasibility_result: Option<Box<FeasibleStartResult>>,
    /// Native record of the solver.
    pub details: SolverDetails,
}

/// Custom solvers can return nested phases with bounds for the tightened domain.
fn has_global_bound(result: &SolveResult) -> bool {
    match &result.details {
        SolverDetails::DividingRectangles(r) if r.lower_bound.is_some() => true,
        SolverDetails::SpatialBranchAndBound(r) if r.bound_rigorous => true,
        SolverDetails::NonlinearBranchAndBound(r) if r.lower_bound.is_some() => true,
        SolverDetails::OuterApproximation(r) if r.lower_bound.is_some() => true,
        _ => {
            result
                .search_result
                .as_deref()
                .is_some_and(has_global_bound)
                || result
                    .refinement_result
                    .as_deref()
                    .is_some_and(has_global_bound)
        }
    }
}

impl SolveResult {
    /// Start an envelope for a returned design and its native record.
    ///
    /// Inputs: the returned design and the native record. Output: an envelope whose
    /// `initial_point` is the same design, with status and solver status `MaxEvaluations`, no
    /// objective, no verdict, zero counts, and no logs or phases. Callers set every field that
    /// their record defines. A custom solver can use this to build its result.
    pub fn new(point: Array1<f64>, details: SolverDetails) -> Self {
        Self {
            initial_point: point.clone(),
            point,
            objective_value: None,
            status: OptimizationStatus::MaxEvaluations,
            solver_status: OptimizationStatus::MaxEvaluations,
            success: false,
            feasible: None,
            constraint_violation: None,
            message: String::new(),
            n_iterations: 0,
            counts: EvaluationCounts::default(),
            initial_objective_value: None,
            final_constraints: None,
            objective_threshold: None,
            elapsed_seconds: 0.0,
            objective_log: None,
            constraint_log: None,
            search_result: None,
            refinement_result: None,
            returned_phase: None,
            feasibility_result: None,
            details,
        }
    }
}

/// Configure the policies that `solve` adds around a solver. The solver itself runs unchanged.
///
/// Each field states its default. The default adds no policy.
#[derive(Clone, Debug)]
pub struct WorkflowOptions {
    /// Retain every objective and constraint callback call in the result logs. Default: `false`.
    ///
    /// The objective and the constraint callback of every phase are wrapped in an
    /// [`ObjectiveLogger`](crate::workflow::ObjectiveLogger) and a
    /// [`ConstraintLogger`](crate::workflow::ConstraintLogger). Policy checks are not logged; the
    /// start check and the rows of a feasible-start recovery are. The logs of two phases are
    /// merged in call order under `log_history_limit`. Logging changes no design and no count.
    pub log_evaluations: bool,
    /// Retained calls per log: `None` keeps every call, `Some(0)` keeps none. The counters keep
    /// every call. Default: `None`.
    pub log_history_limit: Option<usize>,
    /// Return the best feasible design among the start, the retained history, and the final
    /// design. Default: `false`.
    ///
    /// The candidates are the start (with a known objective), each retained history record with a
    /// design and its objective, and the final design; a custom solver gives the start and the
    /// final design only. A candidate is feasible when its residuals meet the row tolerances and
    /// it lies in the bounds and on the integer lattice. The candidates without reused residuals
    /// are evaluated in one batch. A denied callback batch is an `Evaluation` error. The lowest
    /// feasible objective wins (the earliest on a tie) when it is strictly lower than the final
    /// objective or the final design is infeasible. A replacement reports `BestFeasibleSelected`
    /// and `success == false`; `solver_status` keeps the run termination. Its verdict comes from
    /// the candidate residuals under a finite budget, and from one constraint query at an
    /// unlimited budget.
    pub return_best_feasible: bool,
    /// Reuse the residuals that history records hold for the best-feasible selection.
    /// Default: `true`.
    ///
    /// Reuse covers the constrained, pattern-search, and population records and the witness of the
    /// final design. Tradeoff: it saves constraint rows, but it assumes a deterministic constraint
    /// model.
    pub reuse_history_residuals: bool,
    /// A second solver that starts from the returned design, clipped into the bounds.
    /// Default: `None`.
    ///
    /// The refinement design is returned only when its verdict is true and (the search verdict is
    /// not true, or its objective is at most the search objective). A tie keeps the refinement. A
    /// phase without a verdict is checked at its design with one constraint query. The
    /// phase verdicts only select the phase: the returned design is then qualified once more, with
    /// the domain test first. Under a finite budget the
    /// [verified observations](crate::workflow#qualification-of-returned-designs) of the returned
    /// design decide when they all agree. Otherwise, and at an unlimited budget, one
    /// constraint query decides. So `feasible`, `success`, and an `Infeasible` or
    /// `MaxEvaluations` status describe that final check. Both phase results stay;
    /// `initial_point` comes from the search phase; counts, iterations, and logs cover both phases
    /// and the final check.
    pub refinement: Option<PointSolver>,
    /// Recover a feasible start before each phase with `constrained::feasible_start`. Default
    /// `None` (no recovery).
    ///
    /// Before a phase whose problem has constraints and at least one start row, one
    /// constraint batch checks every start row with the source tolerances (never with
    /// `return_constraint_tolerance`). The phase then starts from the first feasible row, and no
    /// recovery runs. Otherwise recovery starts from the row with the smallest summed violation
    /// `sum(max(c, 0)) + sum(|h|)` (the earliest on a tie) and runs on the phase constraints and
    /// bounds; the phase starts from the recovered `point`, also when recovery did not reach
    /// feasibility, and keeps the record in `SolveResult::feasibility_result`. Recovery evaluates
    /// no objective. Its rows are constraint rows of the phase and enter `constraint_log`; it gets
    /// the smaller of its own `max_evaluations` and the remaining rows. A denied start check is
    /// an `Evaluation` error with the denial message. Without constraints or start rows nothing
    /// runs.
    ///
    /// Recovery minimizes the squared tolerance excess with its inner solver and restarts. It
    /// needs finite bounds and a problem without integer coordinates. When a recovery can run, an
    /// infinite bound or an integer coordinate is an input error before any callback.
    pub feasible_start: Option<FeasibleStartOptions>,
    /// One residual tolerance `t` for every returned-design decision. Default `None` keeps the
    /// constraint-source tolerances.
    ///
    /// Behavior: with `Some(t)`, every residual column of a returned design passes when `c <= t`
    /// and `|h| <= t`; the bounds and integer coordinates stay exact. `t` judges the final verdict
    /// (a native verdict becomes `native feasible && the witness passes t`; one query
    /// decides only when a constrained problem has no witness of the design), the best-feasible
    /// candidates, both phase verdicts of a refinement, and the final check of a two-phase solve.
    /// A nominal `Converged` that fails becomes `Infeasible`. The solvers keep searching with their
    /// own tolerances, the start check and the recovery of `feasible_start` keep the source
    /// tolerances, and the mapped workflows keep `constraint_tolerance`. Without constraints `t`
    /// changes no verdict.
    ///
    /// Example: minimize `x` subject to `x >= 0.5`. A search with tolerance 0 returns `0.5`; a
    /// refinement with `1e-6` returns `0.4999995`. Judged at each source tolerance both pass and
    /// the cheaper refinement wins; `Some(0.0)` judges both phases with one rule, so the search
    /// design wins.
    ///
    /// Domain: finite, nonnegative, and not larger than the smallest constraint-source tolerance of
    /// the problem (`DEFAULT_CONSTRAINT_TOLERANCE` when the tolerances are omitted or the problem
    /// has no constraints). Theory: the returned check can then only be stricter than the search,
    /// so a design that the search judged infeasible never becomes feasible, and a converged status
    /// can only change to `Infeasible`; status and `feasible` stay consistent without a second
    /// nominal status.
    pub return_constraint_tolerance: Option<f64>,
    /// Constraint back-off `d`, finite and nonnegative. Default `0.0` (no tightening).
    ///
    /// Behavior: with `d > 0`, the solver phase solves a tightened problem (with `refinement`,
    /// only the refinement phase does). Its bounds come from `backed_off_bounds`, its start rows
    /// are clipped into them, its nonlinear inequalities are `c(x) + d <= 0` (an inactive `-inf`
    /// stays `-inf`), its equalities stay, and every residual has the tolerance `backoff_tolerance`,
    /// or `s_min / 10` with the smallest back-off `s_min`. The tightened source keeps the
    /// `nonfinite_policy` of the problem. A `feasible_start` recovery of the phase runs on the
    /// tightened problem, with its start check at the back-off tolerance. The shift sits above the
    /// loggers and below the counters of a custom solver, so the counts and the logs hold the
    /// original residuals `c`. A nested `solve` inside a tightened custom phase sees `c + d1` and
    /// adds its own shift: `(c + d1) + d2 <= 0` with its own tolerance, and its logs keep the outer
    /// shift. Without constraints only the bounds move. The best-feasible selection of a tightened
    /// phase runs on the tightened problem with the tightened tolerances.
    ///
    /// Final check: the records of a tightened phase (`final_constraints`, candidate residuals)
    /// describe the tightened problem, so one check of the original constraints decides
    /// `feasible` of its design, at any budget, with the source tolerances or
    /// `return_constraint_tolerance`. A denied query gives `MaxEvaluations` and `feasible == None`.
    /// Under a finite budget, a returned tightened refinement keeps the verdict of that query as the
    /// witness of the returned design, so the final check of the two-phase solve adds no query. The
    /// phase result keeps its own status: `Infeasible` from the solver means that the run did not
    /// meet the tightened constraints, while `feasible` describes the original constraints.
    ///
    /// Theory: a design that meets the tightened problem within `t` meets each original
    /// requirement with the margin `s - t >= 0.9 s` (default `t`), so a small model error cannot
    /// make it infeasible. Tradeoff: the design can cost more than a design on the original
    /// boundary; to first order, the extra cost is the sum of each active back-off times its
    /// Lagrange multiplier. Explicit inequalities become `Ax <= b - d`. Equalities stay unchanged.
    /// Integer coordinates are an input error.
    pub constraint_backoff: f64,
    /// Tolerance of every residual of the tightened problem, finite and nonnegative. Default
    /// `None` uses `s_min / 10`. It needs `constraint_backoff > 0`.
    pub backoff_tolerance: Option<f64>,
}

impl Default for WorkflowOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            log_evaluations: false,
            log_history_limit: None,
            return_best_feasible: false,
            reuse_history_residuals: true,
            refinement: None,
            feasible_start: None,
            return_constraint_tolerance: None,
            constraint_backoff: 0.0,
            backoff_tolerance: None,
        }
    }
}

/// Minimize the objective of a bounded problem with a native or custom solver and workflow policies.
///
/// `problem` holds the callbacks, bounds, start rows, integer coordinates, and the total budget.
/// `solver` selects a [`PointSolver`] variant or a [`CustomSolver`]. `workflow` selects the
/// policies; each [`WorkflowOptions`] field states its rule. The output is one [`SolveResult`];
/// its `details` keep the native record of the solver. The
/// [module documentation](crate::workflow) explains the budget and the qualification of returned
/// designs.
///
/// Every input check below runs before any callback, also for the refinement phase, so an invalid
/// refinement option runs no search callback. Checks that need the box or the refinement start
/// (for example velocity-limit lengths, a box-width overflow, or Bayesian start rows outside the
/// box or more than `initial_evaluations`) run when the phase starts.
///
/// # Errors
///
/// `InvalidInput`, before any callback, for:
/// - start rows without one column per design variable or with nonfinite values, and integer
///   coordinates that repeat or exceed the dimension;
/// - a local solver, simulated annealing, basin hopping, natural evolution or CMA-ES without one start row;
/// - integer coordinates outside differential evolution, particle swarm, the genetic algorithm,
///   sampling, controlled random search, artificial bee colony, tree Parzen or random forest;
/// - a Lipschitz certificate in a phase with positive `constraint_backoff`;
/// - SLP, augmented Lagrangian, or MMA without a nonlinear constraint;
/// - a population, sampling, direct search, MMA, Bayesian or sequential model solver with an
///   infinite bound;
/// - an `evaluation_ledger` in the solver options, or `BruteForceOptions::initial_designs`:
///   `solve` owns them;
/// - the `validate` errors of the options of every phase;
/// - Bayesian optimization with constraints that select `NonfiniteModelPolicy::Reject`;
/// - the option values that the domain form of a population solver always rejects: an invalid
///   `PopulationFeasibilityOptions::evaluation` policy; for sampling,
///   `ConstraintSelection::ScalarMerit`, a merit term or a scalarizer, `retain_evaluations`,
///   `BruteForceOptions::lazy_sampling` with explicit points, and, without explicit points, more
///   start rows than `max_evaluations` (so a sampling refinement with `max_evaluations == 0`); for
///   DE, PSO, GA, and CMA-ES, a scalarizer, a merit term under `FeasibleFirst`, and `ScalarMerit`
///   together with `InfeasibleObjectiveEvaluation::Skip`; for GA,
///   `GeneticAlgorithmOptions::reuse_equal_designs`; for GA and CMA-ES,
///   `InfeasibleObjectiveEvaluation::Skip`;
/// - a `return_constraint_tolerance`, `constraint_backoff`, or `backoff_tolerance` outside the
///   domain that its field states, and a positive back-off with integer coordinates;
/// - the `FeasibleStartOptions::validate` errors of `feasible_start`, and, when a recovery can
///   run, an infinite bound or integer coordinates.
///
/// `Evaluation`: a denied start check of `feasible_start`, or a denied best-feasible batch, with
/// the denial message; the denied rows run no callback. Callback errors propagate unchanged, also
/// a denial error that a custom solver propagates.
pub fn solve(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    workflow: &WorkflowOptions,
) -> Result<SolveResult> {
    let started = Instant::now();
    validate_problem(problem)?;
    if let SolverSelection::Native(native) = &solver {
        native.check(problem, problem.initial_design.nrows())?;
    }
    if let Some(refinement) = &workflow.refinement {
        refinement.check(problem, 1)?;
    }
    validate_workflow(problem, workflow)?;
    // Only the last phase uses the tightened box. Its lower bound would not
    // cover designs removed from the caller's domain.
    if workflow.constraint_backoff > 0.0 {
        let tightened = workflow.refinement.as_ref().or(match &solver {
            SolverSelection::Native(native) => Some(*native),
            SolverSelection::Custom(_) => None,
        });
        if matches!(tightened, Some(PointSolver::DividingRectangles(o)) if o.lipschitz_constant.is_some())
        {
            return input_error(
                "a Lipschitz certificate requires the original domain without constraint_backoff"
                    .into(),
            );
        }
    }
    let ledger = EvaluationLedger::new(problem.evaluation_budget);
    let finite_budget = problem.evaluation_budget.total.is_some();
    let Some(refinement) = &workflow.refinement else {
        // Without refinement, the solver phase solves the tightened problem of a back-off.
        let backoff = workflow.constraint_backoff;
        let mut result = run_phase(problem, solver, workflow, &ledger, finite_budget, backoff)?;
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };

    // Observe every callback call of both phases and of their checks. Under a finite budget the
    // final check reads the verified observations of the returned design.
    let observations = RefCell::new(Observations::new(
        finite_budget && problem.constraints.is_some(),
    ));
    let settings = problem.constraints.as_ref().map(|c| c.settings());
    let mut objective = ObservedObjective::new(&mut *problem.objective, &observations);
    let mut callback = problem
        .constraints
        .as_deref_mut()
        .map(|c| ObservedConstraints::new(c.callback_mut(), &observations));
    let mut constraints = callback
        .as_mut()
        .zip(settings.as_ref())
        .map(|(callback, settings)| settings.bind(callback));
    let mut observed = PointProblem {
        objective: &mut objective,
        constraints: constraints.as_mut(),
        bounds: problem.bounds.clone(),
        initial_design: problem.initial_design.clone(),
        integer_variables: problem.integer_variables.clone(),
        evaluation_budget: problem.evaluation_budget,
    };
    let combined = run_two_phase(
        &mut observed,
        solver,
        refinement,
        workflow,
        &ledger,
        &observations,
    );
    drop(observed);
    let learned = constraints.as_ref().map(NonlinearConstraints::settings);
    drop(constraints);
    if let (Some(source), Some(learned)) = (problem.constraints.as_deref_mut(), learned) {
        source.adopt_rows(&learned);
    }
    let mut combined = combined?;
    combined.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(combined)
}

/// Run the search and the refinement phase, select the returned phase, and qualify its design.
///
/// Inputs: the problem with observed callbacks, the search solver, the refinement solver, the
/// workflow options, the solve ledger, and the recorder of the observed callbacks (enabled only
/// under a finite budget). Output: the combined two-phase result, without `elapsed_seconds`.
/// The rules are those of [`WorkflowOptions::refinement`].
fn run_two_phase(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    refinement: &PointSolver,
    workflow: &WorkflowOptions,
    ledger: &EvaluationLedger,
    observations: &RefCell<Observations>,
) -> Result<SolveResult> {
    let finite_budget = problem.evaluation_budget.total.is_some();
    // With refinement, only the refinement phase solves the tightened problem of a back-off.
    let search = run_phase(problem, solver, workflow, ledger, finite_budget, 0.0)?;
    let start = problem.bounds.clip(search.point.view())?;
    let starts = std::mem::replace(&mut problem.initial_design, start.insert_axis(Axis(0)));
    let refined = run_phase(
        problem,
        SolverSelection::Native(refinement),
        workflow,
        ledger,
        finite_budget,
        workflow.constraint_backoff,
    );
    problem.initial_design = starts;
    let refined = refined?;
    // One acceptance rule judges both phases: the source tolerances, or the returned-design one.
    let tolerance = workflow.return_constraint_tolerance;
    let search_verdict = policies::phase_verdict(problem, &search, ledger, tolerance)?;
    let refinement_verdict = policies::phase_verdict(problem, &refined, ledger, tolerance)?;
    let refinement_returned =
        policies::refinement_is_returned(&search, search_verdict, &refined, refinement_verdict);
    let (returned, phase) = if refinement_returned {
        (&refined, ReturnedPhase::Refinement)
    } else {
        (&search, ReturnedPhase::Search)
    };
    // Derivative and subproblem work of both phases; the row counts follow the final check.
    let phase_counts = EvaluationCounts {
        gradient: search.counts.gradient + refined.counts.gradient,
        hessian: search.counts.hessian + refined.counts.hessian,
        hessian_vector_products: search.counts.hessian_vector_products
            + refined.counts.hessian_vector_products,
        subproblems: search.counts.subproblems + refined.counts.subproblems,
        analytic_gradient: sum_available(
            search.counts.analytic_gradient,
            refined.counts.analytic_gradient,
        ),
        analytic_hessian: sum_available(
            search.counts.analytic_hessian,
            refined.counts.analytic_hessian,
        ),
        analytic_constraint_jacobian: sum_available(
            search.counts.analytic_constraint_jacobian,
            refined.counts.analytic_constraint_jacobian,
        ),
        ..EvaluationCounts::default()
    };
    let combined = SolveResult {
        point: returned.point.clone(),
        objective_value: returned.objective_value,
        status: returned.status,
        solver_status: returned.solver_status,
        success: returned.success,
        // The final check below decides the verdict of the returned design.
        feasible: None,
        constraint_violation: None,
        message: returned.message.clone(),
        n_iterations: search.n_iterations + refined.n_iterations,
        counts: phase_counts,
        initial_point: search.initial_point.clone(),
        initial_objective_value: search.initial_objective_value,
        final_constraints: returned.final_constraints.clone(),
        objective_threshold: returned.objective_threshold,
        elapsed_seconds: 0.0,
        objective_log: ObjectiveLog::merged(
            search.objective_log.clone(),
            refined.objective_log.clone(),
            workflow.log_history_limit,
        ),
        constraint_log: ConstraintLog::merged(
            search.constraint_log.clone(),
            refined.constraint_log.clone(),
            workflow.log_history_limit,
        ),
        search_result: None,
        refinement_result: None,
        returned_phase: Some(phase),
        // Each phase keeps its own recovery record; the top level has none.
        feasibility_result: None,
        details: SolverDetails::Sequential,
    };
    // Qualify the returned design once more. A phase verdict decided only the phase selection. Under a finite
    // budget the verified observations of the returned design decide when they all agree. When
    // they disagree, or none exists, or the budget is unlimited, one query decides, so a
    // noisy or stateful model can fail a design that its phase accepted.
    //
    // A returned tightened refinement phase judged its design with one query of the
    // original constraints, with the same tolerance and domain. Under a finite budget that verdict
    // is the witness and comes first, so the tightened phase costs one query and a budget that
    // admitted it is not exhausted by a second query of the same design.
    let tightened = workflow.constraint_backoff > 0.0 && phase == ReturnedPhase::Refinement;
    let tightened_witness = if tightened
        && problem
            .constraints
            .as_deref()
            .is_some_and(|c| c.linear_rows().is_some())
    {
        // Original affine coefficients are available without spending a callback row.
        Some(Witness::Tightened)
    } else if tightened && finite_budget {
        refined
            .feasible
            .map(|verdict| Witness::Known(verdict, refined.constraint_violation))
    } else {
        None
    };
    let witness = tightened_witness.unwrap_or_else(|| {
        let observed = observations.borrow().verdict(
            combined.point.view(),
            problem.constraints.as_deref(),
            tolerance,
        );
        observed.map_or(Witness::Query, |(verdict, violation)| {
            Witness::Known(verdict, Some(violation))
        })
    });
    let mut combined =
        policies::qualify_returned_design(problem, combined, ledger, witness, false, tolerance)?;
    let rows = ledger.counts();
    combined.counts = EvaluationCounts {
        objective: rows.objective,
        objective_batches: rows.objective_batches,
        constraints: rows.constraints,
        constraint_batches: rows.constraint_batches,
        ..phase_counts
    };
    combined.search_result = Some(Box::new(search));
    combined.refinement_result = Some(Box::new(refined));
    Ok(combined)
}

/// Check the start rows and the integer coordinates of a problem before any callback.
///
/// Errors (`InvalidInput`): start rows with another column count than the bounds, nonfinite start
/// values, and integer coordinates that repeat or are not below the dimension.
fn validate_problem(problem: &PointProblem<'_, '_>) -> Result<()> {
    let dimension = problem.bounds.dimension();
    if let Some(rows) = problem
        .constraints
        .as_deref()
        .and_then(|source| source.linear_rows())
    {
        rows.validate(dimension)?;
    }
    if problem.initial_design.ncols() != dimension {
        return input_error("initial_design must have one column per design variable".into());
    }
    if problem
        .initial_design
        .iter()
        .any(|value| !value.is_finite())
    {
        return input_error("initial_design must contain finite values".into());
    }
    let mut seen = vec![false; dimension];
    for &index in &problem.integer_variables {
        if index >= dimension || seen[index] {
            return input_error(
                "integer_variables must be distinct coordinates below the dimension".into(),
            );
        }
        seen[index] = true;
    }
    Ok(())
}

/// Return the smallest constraint-source tolerance of a problem.
///
/// Output: the minimum of the tolerance vectors of `problem.constraints`, or
/// `DEFAULT_CONSTRAINT_TOLERANCE` when the tolerances are omitted (`rows_known() == false`; they
/// will all be that value), when the vectors are empty, or when the problem has no constraints.
fn smallest_source_tolerance(problem: &PointProblem<'_, '_>) -> f64 {
    problem
        .constraints
        .as_deref()
        .filter(|source| source.rows_known())
        .and_then(|source| {
            source
                .tolerances
                .inequality
                .iter()
                .chain(&source.tolerances.equality)
                .copied()
                .reduce(f64::min)
        })
        .unwrap_or(DEFAULT_CONSTRAINT_TOLERANCE)
}

/// Check the workflow options that need the problem, before any callback.
///
/// Errors (`InvalidInput`): a `return_constraint_tolerance` that is negative or nonfinite
/// (`"return_constraint_tolerance must be finite and nonnegative"`) or larger than the smallest
/// constraint-source tolerance (`"return_constraint_tolerance must not exceed the constraint
/// tolerance of the problem"`); a `constraint_backoff` that is negative or nonfinite
/// (`"constraint_backoff must be finite and nonnegative"`); a `backoff_tolerance` that is negative
/// or nonfinite (`"backoff_tolerance must be finite and nonnegative"`) or set without a positive
/// back-off (`"backoff_tolerance requires constraint_backoff > 0"`); a positive back-off with
/// integer coordinates (`"constraint_backoff requires a problem without integer_variables"`); the
/// `FeasibleStartOptions::validate` errors, and, when a recovery can run (the problem has
/// constraints and the solve has a start row: at least one row, or a refinement phase), an
/// infinite bound (`"feasible_start requires finite bounds"`) or integer coordinates
/// (`"feasible_start requires a problem without integer_variables"`).
fn validate_workflow(problem: &PointProblem<'_, '_>, workflow: &WorkflowOptions) -> Result<()> {
    let backoff = workflow.constraint_backoff;
    if !backoff.is_finite() || backoff < 0.0 {
        return input_error("constraint_backoff must be finite and nonnegative".into());
    }
    if let Some(tolerance) = workflow.backoff_tolerance {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return input_error("backoff_tolerance must be finite and nonnegative".into());
        }
        if backoff == 0.0 {
            return input_error("backoff_tolerance requires constraint_backoff > 0".into());
        }
    }
    if backoff > 0.0 && !problem.integer_variables.is_empty() {
        return input_error(
            "constraint_backoff requires a problem without integer_variables".into(),
        );
    }
    if let Some(tolerance) = workflow.return_constraint_tolerance {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return input_error(
                "return_constraint_tolerance must be finite and nonnegative".into(),
            );
        }
        if tolerance > smallest_source_tolerance(problem) {
            return input_error(
                "return_constraint_tolerance must not exceed the constraint tolerance of the problem"
                    .into(),
            );
        }
    }
    if let Some(options) = &workflow.feasible_start {
        options.validate()?;
        let recovers = problem.constraints.is_some()
            && (problem.initial_design.nrows() > 0 || workflow.refinement.is_some());
        if recovers {
            let bounds = &problem.bounds;
            if bounds
                .lower()
                .iter()
                .chain(bounds.upper())
                .any(|value| !value.is_finite())
            {
                return input_error("feasible_start requires finite bounds".into());
            }
            if !problem.integer_variables.is_empty() {
                return input_error(
                    "feasible_start requires a problem without integer_variables".into(),
                );
            }
        }
    }
    Ok(())
}

/// Run one phase: the recovery, the solver, the requested logging and selection, and the
/// qualification of a custom, replaced, rechecked, or tightened design.
///
/// Inputs: the problem, the solver, the workflow options, the solve ledger, the budget rule, and
/// the back-off of this phase (`0.0` for none; a positive value solves the tightened problem and
/// qualifies the design with one query of the original constraints). Output: the phase
/// result. Its `counts` hold the rows and batches that the phase charged to the ledger, its policy
/// checks included, and the derivative counts of the solver.
fn run_phase(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    workflow: &WorkflowOptions,
    ledger: &EvaluationLedger,
    finite_budget: bool,
    backoff: f64,
) -> Result<SolveResult> {
    let started = Instant::now();
    let before = ledger.counts();
    let custom = matches!(solver, SolverSelection::Custom(_));
    let recovery = workflow.feasible_start.as_ref();
    let tolerance = workflow.return_constraint_tolerance;
    let tightening = (backoff > 0.0)
        .then(|| Tightening::new(&problem.bounds, backoff, workflow.backoff_tolerance))
        .transpose()?;
    let logging = workflow
        .log_evaluations
        .then_some(workflow.log_history_limit);
    let ((mut result, feasibility), objective_log, constraint_log) =
        if logging.is_none() && tightening.is_none() {
            (
                recover_and_dispatch(problem, solver, recovery, ledger)?,
                None,
                None,
            )
        } else {
            with_phase_problem(problem, logging, tightening.as_ref(), |phase| {
                recover_and_dispatch(phase, solver, recovery, ledger)
            })?
        };
    if tightening.is_some() && has_global_bound(&result) {
        return input_error(
            "constraint_backoff would restrict the domain of the global gap test".into(),
        );
    }
    result.feasibility_result = feasibility.map(Box::new);
    let mut replaced = false;
    if workflow.return_best_feasible {
        let reuse = workflow.reuse_history_residuals;
        (result, replaced) = match tightening.as_ref() {
            // The tightened problem decides the selection with its own tolerances; the original
            // query below then decides `feasible`.
            Some(tight) => {
                with_phase_problem(problem, None, Some(tight), |phase| {
                    policies::select_best_feasible(phase, result, custom, reuse, ledger, None)
                })?
                .0
            }
            None => {
                policies::select_best_feasible(problem, result, custom, reuse, ledger, tolerance)?
            }
        };
    }
    if tightening.is_some() {
        // The records of a tightened phase describe the tightened problem, so one query
        // of the original constraints decides, at any budget, for native and custom solvers.
        result = policies::qualify_returned_design(
            problem,
            result,
            ledger,
            Witness::Tightened,
            custom,
            tolerance,
        )?;
    } else if custom || replaced {
        // A custom solver gives no trusted verdict, and a replaced design has none of its own.
        let witness = if finite_budget {
            Witness::Recorded
        } else {
            Witness::Query
        };
        result =
            policies::qualify_returned_design(problem, result, ledger, witness, custom, tolerance)?;
    } else if let Some(tolerance) = tolerance {
        // A native verdict is judged once more with the one returned-design tolerance.
        result = policies::recheck_native(problem, result, ledger, tolerance)?;
    }
    // A stricter feasibility check can remove the upper bound without changing the domain.
    if !replaced && result.feasible != Some(true) {
        match &mut result.details {
            SolverDetails::NonlinearBranchAndBound(record) => {
                record.absolute_gap = None;
                record.relative_gap = None;
                record.heuristic_gap = None;
                if record.status == OptimizationStatus::Optimal {
                    record.status = result.status;
                    record.solver_status = result.solver_status;
                    record.feasible = result.feasible;
                    record.success = false;
                    record.message.clone_from(&result.message);
                }
            }
            SolverDetails::OuterApproximation(record) => {
                record.absolute_gap = None;
                record.relative_gap = None;
                record.heuristic_gap = None;
                if record.status == OptimizationStatus::Optimal {
                    record.status = result.status;
                    record.solver_status = result.solver_status;
                    record.feasible = result.feasible;
                    record.success = false;
                    record.message.clone_from(&result.message);
                }
            }
            SolverDetails::SpatialBranchAndBound(record) => {
                record.absolute_gap = None;
                record.relative_gap = None;
                if record.status == OptimizationStatus::Optimal {
                    record.status = result.status;
                    record.solver_status = result.solver_status;
                    record.feasible = result.feasible;
                    record.success = false;
                    record.message.clone_from(&result.message);
                }
            }
            _ => {}
        }
    }
    // After replacement, the nested certificate still belongs to the original solver point.
    if let SolverDetails::DividingRectangles(record) = &mut result.details
        && !replaced
        && result.feasible != Some(true)
    {
        record.gap = None;
        if record.status == OptimizationStatus::Optimal {
            record.status = result.status;
            record.solver_status = result.solver_status;
            record.feasible = result.feasible;
            record.success = false;
            record.message.clone_from(&result.message);
        }
    }
    let rows = ledger.counts();
    result.counts.objective = rows.objective - before.objective;
    result.counts.objective_batches = rows.objective_batches - before.objective_batches;
    result.counts.constraints = rows.constraints - before.constraints;
    result.counts.constraint_batches = rows.constraint_batches - before.constraint_batches;
    if workflow.log_evaluations {
        // Without logging, a custom result keeps the logs of its own nested solve.
        result.objective_log = objective_log;
        result.constraint_log = constraint_log;
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Outcome of one phase run on wrapped callbacks: the run output and both logs.
type WrappedPhase<T> = (T, Option<ObjectiveLog>, Option<ConstraintLog>);

/// Run one phase step on a problem with logged or tightened callbacks, and return both logs.
///
/// Inputs: the problem, `logging` (`Some(log_history_limit)` wraps the objective and the
/// constraint callback in an `ObjectiveLogger` and a `ConstraintLogger`), `tightening` (a
/// back-off: the bounds of `backed_off_bounds`, the start rows clipped into them, and the
/// inequalities shifted by `+d` with the back-off tolerance), and the step to run.
///
/// Layering, from the solver down: the counters of a custom solver (added by `run_custom`), the
/// back-off shift, the loggers, and the callbacks of `problem` (with the observers of a two-phase
/// solve). So the logs and the verified observations hold the original residuals `c`, and a nested
/// back-off adds to an outer one. Without tightening, the rebound source keeps the settings of the
/// problem source, and a tolerance that it sizes is copied back. A tightened source has its own
/// tolerance and is never copied back, so a pending problem source sizes itself with
/// `DEFAULT_CONSTRAINT_TOLERANCE` at its own first evaluation, the original-constraint query.
fn with_phase_problem<T>(
    problem: &mut PointProblem<'_, '_>,
    logging: Option<Option<usize>>,
    tightening: Option<&Tightening>,
    step: impl FnOnce(&mut PointProblem<'_, '_>) -> Result<T>,
) -> Result<WrappedPhase<T>> {
    let settings = match (problem.constraints.as_deref(), tightening) {
        (Some(source), Some(tight)) => Some(
            source
                .settings()
                .tightened(tight.tolerance)?
                .with_backoff(tight.backoff)?,
        ),
        (Some(source), None) => Some(source.settings()),
        (None, _) => None,
    };
    let (bounds, initial_design) = match tightening {
        Some(tight) => {
            let mut starts = problem.initial_design.clone();
            for mut row in starts.rows_mut() {
                let clipped = tight.bounds.clip(row.view())?;
                row.assign(&clipped);
            }
            (tight.bounds.clone(), starts)
        }
        None => (problem.bounds.clone(), problem.initial_design.clone()),
    };
    let mut objective_logger = None;
    let objective: &mut dyn Objective = match logging {
        Some(limit) => {
            objective_logger.insert(ObjectiveLogger::new(&mut *problem.objective, limit))
        }
        None => &mut *problem.objective,
    };
    let mut constraint_logger = None;
    let mut shifted = None;
    let mut source = None;
    if let (Some(constraints), Some(settings)) =
        (problem.constraints.as_deref_mut(), settings.as_ref())
    {
        let raw = constraints.callback_mut();
        source = Some(match (logging, tightening) {
            (None, None) => settings.bind(raw),
            (Some(limit), None) => {
                settings.bind(constraint_logger.insert(ConstraintLogger::new(raw, limit)))
            }
            (None, Some(tight)) => {
                settings.bind(shifted.insert(ShiftedConstraints::new(raw, tight.backoff)))
            }
            (Some(limit), Some(tight)) => {
                let logger = constraint_logger.insert(ConstraintLogger::new(raw, limit));
                settings.bind(shifted.insert(ShiftedConstraints::new(logger, tight.backoff)))
            }
        });
    }
    let mut phase = PointProblem {
        objective,
        constraints: source.as_mut(),
        bounds,
        initial_design,
        integer_variables: problem.integer_variables.clone(),
        evaluation_budget: problem.evaluation_budget,
    };
    let outcome = step(&mut phase);
    drop(phase);
    let learned = source.as_ref().map(NonlinearConstraints::settings);
    drop(source);
    let constraint_log = constraint_logger.map(|logger| logger.history());
    let objective_log = objective_logger.map(|logger| logger.history());
    if tightening.is_none()
        && let (Some(constraints), Some(learned)) = (problem.constraints.as_deref_mut(), learned)
    {
        constraints.adopt_rows(&learned);
    }
    Ok((outcome?, objective_log, constraint_log))
}

/// Recover a feasible start when requested, then run the selected solver once from it.
///
/// Output: the solver result and the recovery record (`None` when no recovery ran). The start
/// rows of `problem` are restored afterwards, so the recovered start changes only this phase.
fn recover_and_dispatch(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    recovery: Option<&FeasibleStartOptions>,
    ledger: &EvaluationLedger,
) -> Result<(SolveResult, Option<FeasibleStartResult>)> {
    let starts = problem.initial_design.clone();
    let outcome = match recovery {
        Some(options) => recover_start(problem, options, ledger)
            .and_then(|feasibility| Ok((dispatch(problem, solver, ledger)?, feasibility))),
        None => dispatch(problem, solver, ledger).map(|result| (result, None)),
    };
    problem.initial_design = starts;
    outcome
}

/// Check the start rows of a constrained phase and recover a feasible start when none passes.
///
/// Input: the phase problem, whose start rows the function replaces, the recovery options, and the
/// solve ledger. Without constraints or start rows the function does nothing and returns `None`.
/// Otherwise one constraint batch checks every start row with the source tolerances. The
/// first feasible row becomes the only start, and the output is `None`. Without a feasible row,
/// `constrained::feasible_start` runs from the row with the smallest summed violation
/// `sum(max(c, 0)) + sum(|h|)` (the earliest on a tie), with the phase bounds and the smaller of
/// its own `max_evaluations` and the remaining rows. Its counted rows are charged to the ledger,
/// its `point` becomes the only start (also without feasibility), and its record is the output.
///
/// Errors: a denied start check returns an `Evaluation` error with the denial message and runs no
/// callback; callback and recovery errors propagate.
fn recover_start(
    problem: &mut PointProblem<'_, '_>,
    options: &FeasibleStartOptions,
    ledger: &EvaluationLedger,
) -> Result<Option<FeasibleStartResult>> {
    let rows = problem.initial_design.nrows();
    let Some(constraints) = problem.constraints.as_deref_mut() else {
        return Ok(None);
    };
    if rows == 0 {
        return Ok(None);
    }
    let records =
        policies::required_residuals(constraints, problem.initial_design.view(), ledger, None)?;
    for (row, record) in records.iter().enumerate() {
        if record.feasible(&constraints.tolerances)? {
            let start = problem.initial_design.row(row).to_owned();
            problem.initial_design = start.insert_axis(Axis(0));
            return Ok(None);
        }
    }
    // Rank the start rows by their summed violation; the earliest row wins a tie, as argmin does.
    let summed = |record: &ConstraintResiduals| -> f64 {
        record.inequality.iter().map(|c| c.max(0.0)).sum::<f64>()
            + record.equality.iter().map(|h| h.abs()).sum::<f64>()
    };
    let mut best = 0;
    for row in 1..rows {
        if summed(&records[row]) < summed(&records[best]) {
            best = row;
        }
    }
    let mut controls = options.clone();
    controls.max_evaluations = capped(options.max_evaluations, ledger.remaining());
    let start = problem.initial_design.row(best).to_owned();
    let recovered = feasible_start(start.view(), &problem.bounds, constraints, &controls)?;
    ledger.charge(&recovered.counts);
    problem.initial_design = recovered.point.clone().insert_axis(Axis(0));
    Ok(Some(recovered))
}

/// Run the selected solver once on the problem callbacks.
fn dispatch(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    ledger: &EvaluationLedger,
) -> Result<SolveResult> {
    match solver {
        SolverSelection::Native(native) => run_native(problem, native, ledger),
        SolverSelection::Custom(custom) => run_custom(problem, custom, ledger),
    }
}

/// Return the smaller of a solver's own row cap and the remaining rows of the solve.
fn capped(own: Option<usize>, remaining: Option<usize>) -> Option<usize> {
    match (own, remaining) {
        (Some(own), Some(remaining)) => Some(own.min(remaining)),
        (own, None) => own,
        (None, remaining) => remaining,
    }
}

/// Add two optional analytic counts; `None` when both are unavailable.
fn sum_available(left: Option<usize>, right: Option<usize>) -> Option<usize> {
    match (left, right) {
        (None, None) => None,
        (left, right) => Some(left.unwrap_or(0) + right.unwrap_or(0)),
    }
}

/// Run a native solver with its row cap set from the remaining budget, and charge its rows.
fn run_native(
    problem: &mut PointProblem<'_, '_>,
    solver: &PointSolver,
    ledger: &EvaluationLedger,
) -> Result<SolveResult> {
    let remaining = ledger.remaining();
    let name = solver.as_str();
    let result = match solver {
        PointSolver::Sqp(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                sequential_quadratic_programming_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::Slp(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                sequential_linear_programming_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::AugmentedLagrangian(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                augmented_lagrangian_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::FeasibleDirections(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                feasible_directions_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::InteriorPoint(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                interior_point_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::TrustRegionSqp(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                trust_region_sqp_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::FilterSqp(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                filter_sqp_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::ReducedHessianSqp(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                reduced_hessian_sqp_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::GeneralizedReducedGradient(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                generalized_reduced_gradient_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::Cobyqa(options) => {
            run_constrained(problem, |objective, start, bounds, constraints| {
                cobyqa_with_budget(
                    objective,
                    start,
                    bounds,
                    constraints,
                    options,
                    remaining,
                    None,
                )
            })?
        }
        PointSolver::GradientProjection(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                gradient_projection_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::MovingAsymptotes(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            run_constrained(problem, |objective, start, bounds, constraints| {
                method_of_moving_asymptotes_with_callbacks(
                    objective,
                    start,
                    bounds,
                    constraints,
                    &options,
                    &mut ConstrainedCallbacks::default(),
                    None,
                )
            })?
        }
        PointSolver::PatternSearch(options) => {
            let mut options = options.clone();
            options.search.max_evaluations = capped(options.search.max_evaluations, remaining);
            let box_bounds = problem.bounds.finite_box()?;
            let start = problem.initial_design.row(0).to_owned();
            match problem.constraints.as_deref_mut() {
                Some(constraints) => from_pattern(pattern_search_with_constraints(
                    &mut *problem.objective,
                    start.view(),
                    &box_bounds,
                    constraints,
                    &options,
                    None,
                )?),
                None => from_box_pattern(pattern_search(
                    &mut *problem.objective,
                    start.view(),
                    &box_bounds,
                    &options.search,
                    None,
                )?),
            }
        }
        PointSolver::TruncatedNewton(solver) => {
            let result = truncated_newton_with_budget(
                &mut *problem.objective,
                problem.initial_design.row(0),
                &problem.bounds,
                problem.constraints.as_deref_mut(),
                &solver.options,
                &solver.evaluation,
                None,
                None,
                None,
                None,
                remaining,
            )?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::TruncatedNewton(Box::new(result));
            envelope
        }
        PointSolver::SpectralProjectedGradient(solver) => {
            let result = spectral_projected_gradient_with_budget(
                &mut *problem.objective,
                problem.initial_design.row(0),
                &problem.bounds,
                problem.constraints.as_deref_mut(),
                &solver.options,
                &solver.evaluation,
                None,
                None,
                remaining,
            )?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::SpectralProjectedGradient(Box::new(result));
            envelope
        }
        PointSolver::PowellConjugateDirections(options) => {
            let result = powell_conjugate_directions_with_budget(
                &mut *problem.objective,
                problem.initial_design.row(0),
                &problem.bounds,
                problem.constraints.as_deref_mut(),
                options,
                None,
                remaining,
            )?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::PowellConjugateDirections(Box::new(result));
            envelope
        }
        PointSolver::Subplex(options) => {
            let result = subplex_with_budget(
                &mut *problem.objective,
                problem.initial_design.row(0),
                &problem.bounds,
                problem.constraints.as_deref_mut(),
                options,
                None,
                remaining,
            )?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::Subplex(Box::new(result));
            envelope
        }
        PointSolver::Cobyla(options) => run_interpolation(
            problem,
            remaining,
            |phase| cobyla(phase, options, None),
            SolverDetails::Cobyla,
        )?,
        PointSolver::Uobyqa(options) => run_interpolation(
            problem,
            remaining,
            |phase| uobyqa(phase, options, None),
            SolverDetails::Uobyqa,
        )?,
        PointSolver::Newuoa(options) => run_interpolation(
            problem,
            remaining,
            |phase| newuoa(phase, options, None),
            SolverDetails::Newuoa,
        )?,
        PointSolver::Bobyqa(options) => run_interpolation(
            problem,
            remaining,
            |phase| bobyqa(phase, options, None),
            SolverDetails::Bobyqa,
        )?,
        PointSolver::Lincoa(options) => run_interpolation(
            problem,
            remaining,
            |phase| lincoa(phase, options, None),
            SolverDetails::Lincoa,
        )?,
        PointSolver::ImplicitFiltering(options) => {
            let result = implicit_filtering_with_budget(
                &mut *problem.objective,
                problem.initial_design.row(0),
                &problem.bounds,
                problem.constraints.as_deref_mut(),
                options,
                None,
                remaining,
            )?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::ImplicitFiltering(Box::new(result));
            envelope
        }
        PointSolver::NelderMead(options) => {
            let mut options = options.clone();
            options.max_evaluations = capped(options.max_evaluations, remaining);
            let start = problem.initial_design.row(0).to_owned();
            from_nelder_mead(nelder_mead(
                &mut *problem.objective,
                start.view(),
                &problem.bounds,
                problem.constraints.as_deref_mut(),
                &options,
                None,
            )?)
        }
        PointSolver::NonlinearBranchAndBound(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = nonlinear_branch_and_bound(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::NonlinearBranchAndBound(Box::new(result));
            envelope
        }
        PointSolver::OuterApproximation(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = outer_approximation(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::OuterApproximation(Box::new(result));
            envelope
        }
        PointSolver::SpatialBranchAndBound(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = spatial_branch_and_bound(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::SpatialBranchAndBound(Box::new(result));
            envelope
        }
        PointSolver::DividingRectangles(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = dividing_rectangles(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::DividingRectangles(Box::new(result));
            envelope
        }
        PointSolver::SimplicialHomology(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = simplicial_homology_global_optimization(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::SimplicialHomology(Box::new(result));
            envelope
        }
        PointSolver::RadialBasis(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            sequential_envelope(
                radial_basis_optimization(problem, &options, None)?,
                SolverDetails::RadialBasis,
            )
        }
        PointSolver::TreeParzenEstimator(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            sequential_envelope(
                tree_parzen_estimator(problem, &options, None)?,
                SolverDetails::TreeParzenEstimator,
            )
        }
        PointSolver::RandomForest(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            sequential_envelope(
                random_forest_optimization(problem, &options, None)?,
                SolverDetails::RandomForest,
            )
        }
        PointSolver::SimulatedAnnealing(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = simulated_annealing(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::SimulatedAnnealing(Box::new(result));
            envelope
        }
        PointSolver::Stogo(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = stogo(problem, &options, None, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::Stogo(Box::new(result));
            envelope
        }
        PointSolver::BasinHopping(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = basin_hopping(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::BasinHopping(Box::new(result));
            envelope
        }
        PointSolver::Multistart(options) => {
            let mut options = options.clone();
            if let Some(limit) = remaining {
                options.max_evaluations = options.max_evaluations.min(limit);
            }
            let result = multistart(problem, &options, None)?;
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.final_constraints = result.final_constraints.clone();
            envelope.details = SolverDetails::Multistart(Box::new(result));
            envelope
        }
        PointSolver::Esch(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
                StartRule::Esch(solver.feasibility.constraint_selection),
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    esch(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        &mut PopulationCallbacks::default(),
                        None,
                    )
                },
            )?
        }
        PointSolver::ControlledRandomSearch(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    controlled_random_search(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        &mut PopulationCallbacks::default(),
                        None,
                    )
                },
            )?
        }
        PointSolver::StochasticRankingEvolutionStrategy(solver) => {
            let mut options = solver.options.clone();
            options.population.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    stochastic_ranking_evolution_strategy(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        &mut PopulationCallbacks::default(),
                        None,
                    )
                },
            )?
        }
        PointSolver::NaturalEvolutionStrategy(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
                StartRule::FirstInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    natural_evolution_strategy(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        &mut PopulationCallbacks::default(),
                        None,
                    )
                },
            )?
        }
        PointSolver::ArtificialBeeColony(solver) => {
            let mut options = solver.options.clone();
            options.population.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    artificial_bee_colony(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        &mut PopulationCallbacks::default(),
                        None,
                    )
                },
            )?
        }
        PointSolver::AntColony(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    ant_colony(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        None,
                    )
                },
            )?
        }
        PointSolver::DifferentialEvolution(solver) => {
            let mut options = solver.options.clone();
            options.population.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                options.population.objective_threshold,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    differential_evolution_with_domain(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        None,
                    )
                },
            )?
        }
        PointSolver::ParticleSwarm(solver) => {
            let mut options = solver.options.clone();
            options.population.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                options.population.objective_threshold,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    particle_swarm_with_domain(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        None,
                    )
                },
            )?
        }
        PointSolver::GeneticAlgorithm(solver) => {
            let mut options = solver.options.clone();
            options.population.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                options.population.objective_threshold,
                StartRule::BestInitial,
                |population, initial| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    genetic_algorithm_with_domain(
                        population,
                        initial,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        None,
                    )
                },
            )?
        }
        PointSolver::CovarianceMatrixAdaptation(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            let mean = problem.initial_design.row(0).to_owned();
            run_population(
                problem,
                name,
                None,
                StartRule::FirstInitial,
                |population, _| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    covariance_matrix_adaptation_with_domain(
                        population,
                        mean.view(),
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        None,
                    )
                },
            )?
        }
        PointSolver::Sampling(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            if solver.points.is_none() && problem.initial_design.nrows() > 0 {
                options.initial_designs = Some(problem.initial_design.clone());
            }
            let threshold = options.objective_threshold;
            let points = solver.points.as_ref().map(|rows| rows.view());
            run_population(
                problem,
                name,
                threshold,
                StartRule::FirstInitial,
                |population, _| {
                    let mut rng = ChaCha8Rng::seed_from_u64(solver.seed);
                    brute_force_sampling_with_callbacks(
                        population,
                        points,
                        &mut rng,
                        &options,
                        &solver.feasibility,
                        &solver.direct,
                        &mut PopulationCallbacks::default(),
                        None,
                    )
                },
            )?
        }
        PointSolver::Bayesian(solver) => {
            let mut options = solver.options.clone();
            options.evaluation_ledger = Some(phase_ledger(remaining));
            run_bayesian(problem, &options, solver.seed)?
        }
        PointSolver::SteepestDescent(solver) => run_gradient(
            problem,
            GradientMethodOptions::SteepestDescent(solver.options.clone()),
            &solver.evaluation,
            remaining,
        )?,
        PointSolver::ConjugateGradient(solver) => run_gradient(
            problem,
            GradientMethodOptions::ConjugateGradient(solver.options.clone()),
            &solver.evaluation,
            remaining,
        )?,
        PointSolver::QuasiNewton(solver) => run_gradient(
            problem,
            GradientMethodOptions::QuasiNewton(solver.options.clone()),
            &solver.evaluation,
            remaining,
        )?,
        PointSolver::ModifiedNewton(solver) => run_gradient(
            problem,
            GradientMethodOptions::ModifiedNewton(solver.options.clone()),
            &solver.evaluation,
            remaining,
        )?,
        PointSolver::LimitedMemoryBfgs(solver) => {
            let mut options = solver.options.clone();
            options.max_evaluations = capped(options.max_evaluations, remaining);
            let start = problem.initial_design.row(0).to_owned();
            let result = match problem.constraints.as_deref_mut() {
                Some(constraints) => limited_memory_bfgs_with_constraints(
                    &mut *problem.objective,
                    start.view(),
                    &problem.bounds,
                    constraints,
                    &options,
                    &solver.evaluation,
                    None,
                    None,
                )?,
                None => limited_memory_bfgs(
                    &mut *problem.objective,
                    start.view(),
                    &problem.bounds,
                    &options,
                    None,
                    None,
                )?,
            };
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::LimitedMemoryBfgs(Box::new(result));
            envelope
        }
        PointSolver::TrustRegion(solver) => {
            let mut options = solver.options.clone();
            options.max_evaluations = capped(options.max_evaluations, remaining);
            let start = problem.initial_design.row(0).to_owned();
            let result = match problem.constraints.as_deref_mut() {
                Some(constraints) => trust_region_with_constraints(
                    &mut *problem.objective,
                    start.view(),
                    &problem.bounds,
                    constraints,
                    &options,
                    &solver.evaluation,
                    None,
                    None,
                    None,
                    None,
                )?,
                None => trust_region(
                    &mut *problem.objective,
                    start.view(),
                    &problem.bounds,
                    &options,
                    None,
                    None,
                    None,
                    None,
                )?,
            };
            let mut envelope = local_envelope(
                &result.point,
                result.objective_value,
                result.status,
                result.solver_status,
                result.success,
                result.feasible,
                &result.message,
                result.n_iterations,
                result.counts,
            );
            envelope.initial_point = result.initial_point.clone();
            envelope.initial_objective_value = result.initial_objective_value;
            envelope.constraint_violation = result.constraint_violation;
            envelope.details = SolverDetails::TrustRegion(Box::new(result));
            envelope
        }
    };
    ledger.charge(&result.counts);
    Ok(result)
}

/// Run one of the four line-search gradient methods from start row 0 and copy its record.
///
/// With problem constraints, the phase minimizes the merit of `evaluation` through
/// `gradient_method_with_constraints`, with default callbacks and hooks. Without constraints the
/// merit equals the objective, so the plain method runs. The phase row cap is the smaller of
/// `max_evaluations` and the remaining rows. The record keeps no residual witness, so
/// `final_constraints` is `None`.
fn run_gradient(
    problem: &mut PointProblem<'_, '_>,
    mut method: GradientMethodOptions,
    evaluation: &EvaluationOptions,
    remaining: Option<usize>,
) -> Result<SolveResult> {
    let local = method.local_mut();
    local.max_evaluations = capped(local.max_evaluations, remaining);
    let start = problem.initial_design.row(0).to_owned();
    let objective = &mut *problem.objective;
    let bounds = &problem.bounds;
    let result = match problem.constraints.as_deref_mut() {
        Some(constraints) => gradient_method_with_constraints(
            &method,
            objective,
            start.view(),
            bounds,
            constraints,
            evaluation,
            GradientCallbacks::default(),
            GradientMethodHooks::default(),
        )?,
        None => match &method {
            GradientMethodOptions::SteepestDescent(options) => steepest_descent(
                objective,
                start.view(),
                bounds,
                options,
                GradientCallbacks::default(),
            )?,
            GradientMethodOptions::ConjugateGradient(options) => conjugate_gradient(
                objective,
                start.view(),
                bounds,
                options,
                GradientCallbacks::default(),
                None,
            )?,
            GradientMethodOptions::QuasiNewton(options) => quasi_newton(
                objective,
                start.view(),
                bounds,
                options,
                GradientCallbacks::default(),
            )?,
            GradientMethodOptions::ModifiedNewton(options) => modified_newton(
                objective,
                start.view(),
                bounds,
                options,
                GradientCallbacks::default(),
                None,
            )?,
        },
    };
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.constraint_violation = result.constraint_violation;
    envelope.details = SolverDetails::Gradient(Box::new(result));
    Ok(envelope)
}

/// Return a ledger for one population phase that admits the remaining rows of the solve.
///
/// The phase counts its own rows, so its `max_evaluations` keeps its per-run meaning.
fn phase_ledger(remaining: Option<usize>) -> EvaluationLedger {
    EvaluationLedger::new(EvaluationBudget { total: remaining })
}

/// Run one constrained native solver from start row 0, with a bound-only channel when needed.
///
/// SQP without constraints receives `NonlinearConstraints::bound_only`, whose empty callback is
/// checked once and counted as one constraint row.
pub(crate) fn run_constrained(
    problem: &mut PointProblem<'_, '_>,
    mut run: impl FnMut(
        &mut dyn Objective,
        ArrayView1<'_, f64>,
        &PointBounds,
        &mut NonlinearConstraints<'_>,
    ) -> Result<ConstrainedOptimizationResult>,
) -> Result<SolveResult> {
    let start = problem.initial_design.row(0).to_owned();
    let result = match problem.constraints.as_deref_mut() {
        Some(constraints) => run(
            &mut *problem.objective,
            start.view(),
            &problem.bounds,
            constraints,
        )?,
        None => {
            let mut empty = |_: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
                ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))
            };
            let mut bound_only = NonlinearConstraints::bound_only(&mut empty);
            run(
                &mut *problem.objective,
                start.view(),
                &problem.bounds,
                &mut bound_only,
            )?
        }
    };
    Ok(from_constrained(result, start))
}

/// Copy the shared fields of a native local result into a new envelope.
///
/// Inputs: the fields that every local result record has. The caller moves the record itself into
/// `details` afterwards, so no record is copied.
#[allow(clippy::too_many_arguments)]
fn local_envelope(
    point: &Array1<f64>,
    objective_value: Option<f64>,
    status: OptimizationStatus,
    solver_status: OptimizationStatus,
    success: bool,
    feasible: Option<bool>,
    message: &str,
    n_iterations: usize,
    counts: EvaluationCounts,
) -> SolveResult {
    let mut envelope = SolveResult::new(point.clone(), SolverDetails::Custom);
    envelope.objective_value = objective_value;
    envelope.status = status;
    envelope.solver_status = solver_status;
    envelope.success = success;
    envelope.feasible = feasible;
    envelope.message = message.to_owned();
    envelope.n_iterations = n_iterations;
    envelope.counts = counts;
    envelope
}

/// Keep the observation and its measured constraints together in the workflow.
fn sequential_envelope<I>(
    result: SequentialModelResult<I>,
    details: fn(Box<SequentialModelResult<I>>) -> SolverDetails,
) -> SolveResult {
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.constraint_violation = result.constraint_violation;
    envelope.final_constraints = result.final_constraints.clone();
    envelope.details = details(Box::new(result));
    envelope
}

/// Charge the remaining phase budget and keep the typed history and residual witness.
fn run_interpolation<I>(
    problem: &mut PointProblem<'_, '_>,
    remaining: Option<usize>,
    run: impl FnOnce(&mut PointProblem<'_, '_>) -> Result<InterpolationResult<I>>,
    details: fn(Box<InterpolationResult<I>>) -> SolverDetails,
) -> Result<SolveResult> {
    // The remaining budget may be zero. The solver's own limit must stay positive.
    let result = run(&mut PointProblem {
        objective: &mut *problem.objective,
        constraints: problem.constraints.as_deref_mut(),
        bounds: problem.bounds.clone(),
        initial_design: problem.initial_design.clone(),
        integer_variables: problem.integer_variables.clone(),
        evaluation_budget: EvaluationBudget { total: remaining },
    })?;
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.constraint_violation = result.constraint_violation;
    envelope.final_constraints = result.final_constraints.clone();
    envelope.details = details(Box::new(result));
    Ok(envelope)
}

/// Copy a constrained native result into the envelope. `start` is the start row of the solve.
fn from_constrained(result: ConstrainedOptimizationResult, start: Array1<f64>) -> SolveResult {
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = start;
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.final_constraints = result.final_constraints.clone();
    envelope.constraint_violation = result.constraint_violation;
    envelope.details = SolverDetails::Constrained(Box::new(result));
    envelope
}

/// Copy a constrained pattern-search result into the envelope.
fn from_pattern(result: ConstrainedPatternSearchResult) -> SolveResult {
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.final_constraints = result.final_constraints.clone();
    envelope.constraint_violation = result.constraint_violation;
    envelope.details = SolverDetails::PatternSearch(Box::new(result));
    envelope
}

/// Copy a box-only pattern-search result into the envelope; it has no residuals.
fn from_box_pattern(result: PatternSearchResult) -> SolveResult {
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    // A box-only search reads no residual: an evaluated design has zero residual excess.
    envelope.constraint_violation = result.feasible.map(|_| 0.0);
    envelope.details = SolverDetails::UnconstrainedPatternSearch(Box::new(result));
    envelope
}

/// Copy a Nelder-Mead result into the envelope.
fn from_nelder_mead(result: NelderMeadResult) -> SolveResult {
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.final_constraints = result.final_constraints.clone();
    envelope.constraint_violation = result.constraint_violation;
    envelope.details = SolverDetails::NelderMead(Box::new(result));
    envelope
}

/// Select the start candidate of a population result for the start fields of the envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartRule {
    /// DE, PSO, GA: the initial member with the smallest violation, then the smallest finite
    /// objective (`None` last), the earliest on a tie.
    BestInitial,
    /// ESCH applies its survivor ranking to the initial parents.
    Esch(crate::population::ConstraintSelection),
    /// CMA-ES (the evaluated initial mean) and sampling (the first observed row).
    FirstInitial,
}

/// Return the start candidate of a population result by its start rule, when one was retained.
pub(crate) fn population_start(
    result: &FeasiblePopulationResult,
    rule: StartRule,
) -> Option<&FeasiblePopulationCandidate> {
    let initial = result.initial_population.as_ref()?;
    match rule {
        StartRule::FirstInitial => initial.first(),
        StartRule::Esch(selection) => initial
            .iter()
            .min_by(|a, b| crate::population::esch::selection_order(a, b, selection)),
        StartRule::BestInitial => {
            let mut best: Option<&FeasiblePopulationCandidate> = None;
            for candidate in initial {
                let better = best.is_none_or(|incumbent| {
                    candidate.violation < incumbent.violation
                        || (candidate.violation == incumbent.violation
                            && match (candidate.objective_value, incumbent.objective_value) {
                                (Some(value), Some(other)) => value < other,
                                (Some(_), None) => true,
                                _ => false,
                            })
                });
                if better {
                    best = Some(candidate);
                }
            }
            best
        }
    }
}

/// Run one population or sampling solver on a finite box and copy its record into the envelope.
///
/// Inputs: the problem, the solver name, the active objective threshold, the start rule, and the
/// solver call, which receives the population problem and the start rows (`None` for an empty start).
fn run_population(
    problem: &mut PointProblem<'_, '_>,
    name: &str,
    objective_threshold: Option<f64>,
    rule: StartRule,
    run: impl FnOnce(
        &mut PopulationProblem<'_, '_>,
        Option<ArrayView2<'_, f64>>,
    ) -> Result<FeasiblePopulationResult>,
) -> Result<SolveResult> {
    let box_bounds: DesignBox = problem.bounds.finite_box()?;
    let starts = problem.initial_design.clone();
    let initial = (starts.nrows() > 0).then(|| starts.view());
    let mut population = PopulationProblem {
        objective: &mut *problem.objective,
        bounds: &box_bounds,
        constraints: problem.constraints.as_deref_mut(),
        integer_variables: problem.integer_variables.clone(),
    };
    let result = run(&mut population, initial)?;
    let planned = result
        .planned_initial_population
        .as_ref()
        .filter(|rows| rows.nrows() > 0)
        .map(|rows| rows.row(0).to_owned())
        .or_else(|| (starts.nrows() > 0).then(|| starts.row(0).to_owned()))
        .unwrap_or_else(|| box_bounds.lower().clone());
    let point = result.point.clone().unwrap_or_else(|| planned.clone());
    let witness = result.selected_residuals.clone();
    let (initial_point, initial_objective_value) = population_start(&result, rule)
        .map_or((planned, None), |candidate| {
            (candidate.point.clone(), candidate.objective_value)
        });
    let mut envelope = SolveResult::new(point, SolverDetails::Custom);
    envelope.objective_value = result.objective_value;
    envelope.status = result.public_status();
    envelope.solver_status = result.solver_status.status();
    envelope.success = result.success;
    envelope.feasible = result.qualification_available.then_some(result.feasible);
    envelope.constraint_violation = result.constraint_violation;
    envelope.message = format!(
        "The {name} run stopped with {}.",
        result.solver_status.as_str()
    );
    envelope.n_iterations = result.n_iterations;
    envelope.counts = result.counts;
    envelope.initial_point = initial_point;
    envelope.initial_objective_value = initial_objective_value;
    envelope.final_constraints = witness;
    envelope.objective_threshold = objective_threshold;
    envelope.details = SolverDetails::Population(Box::new(result));
    Ok(envelope)
}

/// Run Bayesian optimization on the finite box of a problem and copy its record into the envelope.
///
/// Inputs: the problem, the options (their `evaluation_ledger` is the phase ledger), and the seed
/// of the `ChaCha8Rng` stream. The start rows are the supplied initial design (`None` for an empty
/// start, so the solver samples every initial row). Output: the envelope with the shared fields
/// of the record, and the record in `details`. Errors: the input and callback errors of
/// `bayesian_optimization`.
fn run_bayesian(
    problem: &mut PointProblem<'_, '_>,
    options: &BayesianOptions,
    seed: u64,
) -> Result<SolveResult> {
    let box_bounds: DesignBox = problem.bounds.finite_box()?;
    let starts = problem.initial_design.clone();
    let initial = (starts.nrows() > 0).then(|| starts.view());
    let constrained = problem.constraints.is_some();
    let mut population = PopulationProblem {
        objective: &mut *problem.objective,
        bounds: &box_bounds,
        constraints: problem.constraints.as_deref_mut(),
        integer_variables: problem.integer_variables.clone(),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = bayesian_optimization(&mut population, initial, &mut rng, options)?;
    Ok(from_bayesian(result, constrained))
}

/// Copy a Bayesian result into the envelope.
///
/// `final_constraints` is the residual record of the selected observation when the problem has
/// constraints and the record has a verdict; otherwise `None`, for example after the budget
/// denied a requested fresh final observation. `objective_threshold` is the threshold of the run
/// when it is above `-inf`, the inactive default.
fn from_bayesian(result: BayesianOptimizationResult, constrained: bool) -> SolveResult {
    let mut envelope = local_envelope(
        &result.point,
        result.objective_value,
        result.status,
        result.solver_status,
        result.success,
        result.feasible,
        &result.message,
        result.n_iterations,
        result.counts,
    );
    envelope.initial_point = result.initial_point.clone();
    envelope.initial_objective_value = result.initial_objective_value;
    envelope.final_constraints = result
        .selected_observation_index
        .filter(|_| constrained && result.feasible.is_some())
        .and_then(|index| result.evaluated_constraints.get(index))
        .cloned();
    envelope.constraint_violation = result.constraint_violation;
    envelope.objective_threshold =
        (result.objective_threshold > f64::NEG_INFINITY).then_some(result.objective_threshold);
    envelope.details = SolverDetails::Bayesian(Box::new(result));
    envelope
}

/// Count every call of an objective on the solve ledger before it runs.
///
/// A denied reservation returns an evaluation error and runs no callback. The ledger keeps the
/// denial flag, so a solver that swallows the error cannot claim convergence.
struct CountedProblemObjective<'a> {
    /// Wrapped objective.
    objective: &'a mut dyn Objective,
    /// Solve ledger.
    ledger: EvaluationLedger,
}

impl Objective for CountedProblemObjective<'_> {
    /// Reserve and record one objective row, then evaluate one design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        let mut reservation = self.ledger.reserve(1, 0).map_err(budget_error)?;
        reservation.begin_objective(1)?;
        self.objective.evaluate(point)
    }

    /// Forward the row-batch choice of the wrapped objective.
    fn accepts_row_batches(&self) -> bool {
        self.objective.accepts_row_batches()
    }

    fn allows_positive_infinity(&self) -> bool {
        self.objective.allows_positive_infinity()
    }

    /// Reserve and record the rows of one batch, then evaluate it.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let mut reservation = self
            .ledger
            .reserve(points.nrows(), 0)
            .map_err(budget_error)?;
        reservation.begin_objective(points.nrows())?;
        self.objective.evaluate_rows(points)
    }
}

/// Count every call of a constraint callback on the solve ledger before it runs.
struct CountedProblemConstraints<'a> {
    /// Wrapped residual callback.
    constraints: &'a mut dyn ConstraintCallback,
    /// Solve ledger.
    ledger: EvaluationLedger,
}

impl ConstraintCallback for CountedProblemConstraints<'_> {
    /// Reserve and record one constraint row, then evaluate one design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        let mut reservation = self.ledger.reserve(0, 1).map_err(budget_error)?;
        reservation.begin_constraints(1)?;
        self.constraints.evaluate(point)
    }

    /// Forward the row-batch choice of the wrapped callback.
    fn accepts_row_batches(&self) -> bool {
        self.constraints.accepts_row_batches()
    }

    /// Reserve and record the rows of one batch, then evaluate it.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        let mut reservation = self
            .ledger
            .reserve(0, points.nrows())
            .map_err(budget_error)?;
        reservation.begin_constraints(points.nrows())?;
        self.constraints.evaluate_rows(points)
    }
}

/// Convert a budget denial into the callback error that a custom solver receives.
///
/// The best-feasible selection also returns this error for a denied candidate batch.
pub(super) fn budget_error(denial: EvaluationBudgetExceeded) -> DesignOptError {
    DesignOptError::Evaluation(denial.to_string())
}

/// Run a custom solver on counted callbacks with the remaining budget.
///
/// The counters wrap the (possibly logged or tightened) callbacks, so a denied call reaches no
/// logger, and a nested `solve` of the custom solver sees the residuals of a tightened phase.
pub(crate) fn run_custom(
    problem: &mut PointProblem<'_, '_>,
    solver: &mut dyn CustomSolver,
    ledger: &EvaluationLedger,
) -> Result<SolveResult> {
    let settings = problem.constraints.as_ref().map(|c| c.settings());
    let mut objective = CountedProblemObjective {
        objective: &mut *problem.objective,
        ledger: ledger.clone(),
    };
    let mut counted_callback =
        problem
            .constraints
            .as_deref_mut()
            .map(|c| CountedProblemConstraints {
                constraints: c.callback_mut(),
                ledger: ledger.clone(),
            });
    let mut counted_constraints = counted_callback
        .as_mut()
        .zip(settings.as_ref())
        .map(|(callback, settings)| settings.bind(callback));
    let mut counted = PointProblem {
        objective: &mut objective,
        constraints: counted_constraints.as_mut(),
        bounds: problem.bounds.clone(),
        initial_design: problem.initial_design.clone(),
        integer_variables: problem.integer_variables.clone(),
        evaluation_budget: EvaluationBudget {
            total: ledger.remaining(),
        },
    };
    let result = solver.solve(&mut counted);
    drop(counted);
    let learned = counted_constraints
        .as_ref()
        .map(NonlinearConstraints::settings);
    drop(counted_constraints);
    drop(counted_callback);
    if let (Some(constraints), Some(learned)) = (problem.constraints.as_deref_mut(), learned) {
        constraints.adopt_rows(&learned);
    }
    result
}

/// Return an input error with the given message.
fn input_error<T>(message: String) -> Result<T> {
    Err(DesignOptError::InvalidInput(message))
}
