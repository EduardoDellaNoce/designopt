//! Select a native or custom scalar solver for one bounded problem and run the workflow policies.
//!
//! Behavior: `solve` checks the problem and the solver choice before any callback, runs the
//! selected solver (one phase), applies the requested workflow policies, and returns one
//! `SolveResult` envelope. With `WorkflowOptions::refinement` it runs a second phase from the
//! returned design and keeps both phase results. One evaluation ledger counts every callback row
//! of the solve: all phases and all policy checks.
//!
//! Theory: the native solvers keep their own result records and their own feasibility verdicts.
//! The envelope copies the shared fields of those records, so one interface serves every solver
//! without a loss of evidence: the native record stays in `SolveResult::details`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::logging::{ConstraintLog, ConstraintLogger, ObjectiveLog, ObjectiveLogger};
use super::policies::{self, Observations, ObservedConstraints, ObservedObjective, Witness};
use crate::accounting::{EvaluationBudget, EvaluationBudgetExceeded, EvaluationLedger};
use crate::bayesian::{BayesianOptimizationResult, BayesianOptions, bayesian_optimization};
use crate::constrained::{
    AugmentedLagrangianOptions, ConstrainedCallbacks, ConstrainedOptimizationResult,
    ConstraintCallback, ConstraintResiduals, MovingAsymptotesOptions, NonfiniteModelPolicy,
    NonlinearConstraints, SequentialOptions, augmented_lagrangian_with_callbacks,
    method_of_moving_asymptotes_with_callbacks, sequential_linear_programming_with_callbacks,
    sequential_quadratic_programming_with_callbacks,
};
use crate::gradient_methods::{
    GradientCallbacks, GradientMethod, GradientMethodHooks, GradientOptimizationResult,
    LocalOptions, conjugate_gradient, gradient_method_with_constraints, modified_newton,
    quasi_newton, steepest_descent,
};
use crate::nelder_mead::{NelderMeadOptions, NelderMeadResult, nelder_mead};
use crate::population::{
    BruteForceOptions, CovarianceMatrixAdaptationOptions, DifferentialEvolutionOptions,
    DirectSamplingOptions, FeasiblePopulationCandidate, FeasiblePopulationResult,
    GeneticAlgorithmOptions, InfeasibleObjectiveEvaluation, LAZY_SAMPLING_WITH_POINTS,
    ParetoSearchOptions, ParticleSwarmOptions, PopulationCallbacks, PopulationFeasibilityOptions,
    PopulationProblem, brute_force_sampling_with_callbacks,
    covariance_matrix_adaptation_with_domain, differential_evolution_with_domain,
    genetic_algorithm_with_domain, particle_swarm_with_domain, validate_feasibility_options,
};
use crate::trust_region::{
    TrustRegionOptions, TrustRegionResult, trust_region, trust_region_with_constraints,
};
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
    /// Optional nonlinear residuals with their tolerances and nonfinite policy.
    pub constraints: Option<&'model mut NonlinearConstraints<'constraint>>,
    /// Design bounds. Population, sampling, pattern-search, Nelder-Mead, MMA, and Bayesian solvers
    /// need finite bounds.
    pub bounds: PointBounds,
    /// Zero or more start rows, one design per row. Local solvers and CMA-ES require exactly one row.
    pub initial_design: Array2<f64>,
    /// Distinct zero-based integer coordinates. Only DE, PSO, GA, and sampling accept them (as in DesignOptPy).
    pub integer_variables: Vec<usize>,
    /// Total objective-plus-constraint callback rows of the whole solve, all phases included.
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
    /// Seed of the `ChaCha8Rng` stream. Native seeds do not reproduce NumPy samples.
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
    /// Explicit sample rows. When set, they replace the start rows, as DesignOptPy `points` does.
    pub points: Option<Array2<f64>>,
    /// Seed of the `ChaCha8Rng` stream of generated samples.
    pub seed: u64,
}

/// Bayesian optimization options and the seed of its random stream.
///
/// `solve` passes no `BayesianCallbacks`, as DesignOptPy `solve` passes options only. A caller
/// who needs a callback calls `bayesian::bayesian_optimization_with_callbacks` directly or wraps
/// it in a `CustomSolver`.
#[derive(Clone, Debug, Default)]
pub struct BayesianSolver {
    /// Options of the run. `evaluation_ledger` must stay `None`: `solve` owns the budget.
    pub options: BayesianOptions,
    /// Seed of the `ChaCha8Rng` stream. Native seeds do not reproduce NumPy samples.
    pub seed: u64,
}

/// Pareto search options with domain policies and a seed, for the mapped Pareto workflow.
#[derive(Clone, Debug, Default)]
pub struct ParetoSolver {
    /// Population, archive, budget, and hypervolume-target controls.
    pub options: ParetoSearchOptions,
    /// Constraint cap, integer projection, and infeasible-population policies.
    pub feasibility: PopulationFeasibilityOptions,
    /// Seed of the `ChaCha8Rng` stream.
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
/// objective, and the phase runs the plain entry point, as DesignOptPy does. Custom derivatives,
/// hooks, and line searches stay reachable through `SolverSelection::Custom`.
#[derive(Clone, Debug, Default)]
pub struct GradientSolver<O> {
    /// Native options of the method. `max_evaluations` caps objective plus constraint rows.
    pub options: O,
    /// Merit policy applied to the residuals of the problem constraints (DesignOptPy `LocalOptions.evaluation`).
    pub evaluation: EvaluationOptions,
}

/// Select one native scalar solver with its options.
///
/// Every variant is a scalar solver, so every variant can also refine (`WorkflowOptions::refinement`).
/// The names of `as_str` are those of DesignOptPy `solve`.
#[derive(Clone, Debug)]
pub enum PointSolver {
    /// Sequential quadratic programming, `"sqp"`, the default. SQP is the closest native analog
    /// of the DesignOptPy default, SciPy SLSQP. Without constraints it solves the bound-only model.
    Sqp(SequentialOptions),
    /// Sequential linear programming, `"slp"`. It needs at least one nonlinear constraint.
    Slp(SequentialOptions),
    /// Augmented Lagrangian, `"augmented-lagrangian"`. It needs at least one nonlinear constraint.
    AugmentedLagrangian(AugmentedLagrangianOptions),
    /// Method of moving asymptotes, `"mma"`. It needs finite bounds and a nonlinear constraint.
    MovingAsymptotes(MovingAsymptotesOptions),
    /// Coordinate pattern search, `"pattern-search"`. Without constraints it runs the box-only search.
    PatternSearch(ConstrainedPatternSearchOptions),
    /// Bounded Nelder-Mead simplex, `"nelder-mead"`.
    NelderMead(NelderMeadOptions),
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
    /// Nonlinear conjugate gradient, `"conjugate-gradient"`, with the Fletcher-Reeves coefficient.
    ConjugateGradient(GradientSolver<LocalOptions>),
    /// Dense inverse BFGS quasi-Newton, `"quasi-newton"`.
    QuasiNewton(GradientSolver<LocalOptions>),
    /// Modified Newton with numerical Hessians, `"modified-newton"`.
    ModifiedNewton(GradientSolver<LocalOptions>),
    /// Projected limited-memory BFGS, `"limited-memory-bfgs"`.
    LimitedMemoryBfgs(GradientSolver<LimitedMemoryBfgsOptions>),
    /// Truncated-Newton trust region, `"trust-region"`.
    TrustRegion(GradientSolver<TrustRegionOptions>),
}

impl Default for PointSolver {
    /// Use SQP with `SequentialOptions::default()`, the closest native analog of SciPy SLSQP.
    fn default() -> Self {
        Self::Sqp(SequentialOptions::default())
    }
}

impl PointSolver {
    /// Return the solver name that DesignOptPy `solve` uses.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Sqp(_) => "sqp",
            Self::Slp(_) => "slp",
            Self::AugmentedLagrangian(_) => "augmented-lagrangian",
            Self::MovingAsymptotes(_) => "mma",
            Self::PatternSearch(_) => "pattern-search",
            Self::NelderMead(_) => "nelder-mead",
            Self::DifferentialEvolution(_) => "differential-evolution",
            Self::ParticleSwarm(_) => "particle-swarm",
            Self::GeneticAlgorithm(_) => "genetic-algorithm",
            Self::CovarianceMatrixAdaptation(_) => "covariance-matrix-adaptation",
            Self::Sampling(_) => "sampling",
            Self::Bayesian(_) => "bayesian",
            Self::SteepestDescent(_) => "steepest-descent",
            Self::ConjugateGradient(_) => "conjugate-gradient",
            Self::QuasiNewton(_) => "quasi-newton",
            Self::ModifiedNewton(_) => "modified-newton",
            Self::LimitedMemoryBfgs(_) => "limited-memory-bfgs",
            Self::TrustRegion(_) => "trust-region",
        }
    }

    /// Return the solver of an exact name with default options and seed 0, or `None`.
    ///
    /// Names follow `as_str`, without case folding or aliases. A gradient method gets the default
    /// policy, which adds no constraint term.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sqp" => Self::Sqp(SequentialOptions::default()),
            "slp" => Self::Slp(SequentialOptions::default()),
            "augmented-lagrangian" => {
                Self::AugmentedLagrangian(AugmentedLagrangianOptions::default())
            }
            "mma" => Self::MovingAsymptotes(MovingAsymptotesOptions::default()),
            "pattern-search" => Self::PatternSearch(ConstrainedPatternSearchOptions::default()),
            "nelder-mead" => Self::NelderMead(NelderMeadOptions::default()),
            "differential-evolution" => Self::DifferentialEvolution(PopulationSolver::default()),
            "particle-swarm" => Self::ParticleSwarm(PopulationSolver::default()),
            "genetic-algorithm" => Self::GeneticAlgorithm(PopulationSolver::default()),
            "covariance-matrix-adaptation" => {
                Self::CovarianceMatrixAdaptation(PopulationSolver::default())
            }
            "sampling" => Self::Sampling(SamplingSolver::default()),
            "bayesian" => Self::Bayesian(BayesianSolver::default()),
            "steepest-descent" => Self::SteepestDescent(GradientSolver::default()),
            "conjugate-gradient" => Self::ConjugateGradient(GradientSolver::default()),
            "quasi-newton" => Self::QuasiNewton(GradientSolver::default()),
            "modified-newton" => Self::ModifiedNewton(GradientSolver::default()),
            "limited-memory-bfgs" => Self::LimitedMemoryBfgs(GradientSolver::default()),
            "trust-region" => Self::TrustRegion(GradientSolver::default()),
            _ => return None,
        })
    }

    /// Return true for a solver that starts from exactly one design: the local solvers and CMA-ES.
    fn needs_one_start(&self) -> bool {
        !matches!(
            self,
            Self::DifferentialEvolution(_)
                | Self::ParticleSwarm(_)
                | Self::GeneticAlgorithm(_)
                | Self::Sampling(_)
                | Self::Bayesian(_)
        )
    }

    /// Return true for a solver that accepts integer coordinates: DE, PSO, GA, and sampling.
    fn accepts_integer_variables(&self) -> bool {
        matches!(
            self,
            Self::DifferentialEvolution(_)
                | Self::ParticleSwarm(_)
                | Self::GeneticAlgorithm(_)
                | Self::Sampling(_)
        )
    }

    /// Check the solver choice against one problem before any callback.
    ///
    /// Inputs: the problem and its number of start rows (one for a refinement phase).
    /// Errors (`InvalidInput`): see "Input errors" in the rustdoc of `solve`. The workflow always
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
        let needs_constraints = matches!(
            self,
            Self::Slp(_) | Self::AugmentedLagrangian(_) | Self::MovingAsymptotes(_)
        );
        if needs_constraints && problem.constraints.is_none() {
            return input_error(format!("{name} requires at least one nonlinear constraint"));
        }
        let needs_finite_bounds = !matches!(
            self,
            Self::Sqp(_)
                | Self::Slp(_)
                | Self::AugmentedLagrangian(_)
                | Self::SteepestDescent(_)
                | Self::ConjugateGradient(_)
                | Self::QuasiNewton(_)
                | Self::ModifiedNewton(_)
                | Self::LimitedMemoryBfgs(_)
                | Self::TrustRegion(_)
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
        let owned = |field: &str| {
            input_error(format!(
                "{name} options must not carry {field}; solve owns it"
            ))
        };
        match self {
            Self::Sqp(options) | Self::Slp(options) => options.validate(),
            Self::AugmentedLagrangian(options) => options.validate(),
            Self::MovingAsymptotes(options) => options.validate(),
            Self::PatternSearch(options) => options.search.validate(),
            Self::NelderMead(options) => options.validate(),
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
                // Without explicit points, the start rows become the initial samples, and the
                // sampler rejects more initial samples than `max_evaluations`. A refinement phase
                // has one start row, so `max_evaluations == 0` always fails there.
                if solver.points.is_none() && start_rows > solver.options.max_evaluations {
                    return input_error(
                        "initial rows must fit the population and match the box dimension".into(),
                    );
                }
                Ok(())
            }
            Self::Bayesian(solver) => {
                if solver.options.evaluation_ledger.is_some() {
                    return owned("evaluation_ledger");
                }
                // The solver has no rejected-design state, so it rejects this policy whatever
                // the box and the start; a refinement phase must reject it before the search.
                if problem
                    .constraints
                    .as_ref()
                    .is_some_and(|source| source.nonfinite_policy == NonfiniteModelPolicy::Reject)
                {
                    return input_error(
                        "bayesian_optimization requires finite model values".into(),
                    );
                }
                solver.options.validate()
            }
            Self::SteepestDescent(solver)
            | Self::ConjugateGradient(solver)
            | Self::QuasiNewton(solver)
            | Self::ModifiedNewton(solver) => {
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
/// penalty/barrier method or a nested `workflow::solve` call with its own workflow options.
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
    /// Return the name that DesignOptPy `returned_phase` uses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Refinement => "refinement",
        }
    }

    /// Return the phase of an exact name, or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "search" => Some(Self::Search),
            "refinement" => Some(Self::Refinement),
            _ => None,
        }
    }
}

/// Keep the native result record of the solver that produced a `SolveResult`.
#[derive(Clone, Debug)]
pub enum SolverDetails {
    /// SQP, SLP, augmented Lagrangian, or MMA.
    Constrained(Box<ConstrainedOptimizationResult>),
    /// Pattern search with nonlinear constraints.
    PatternSearch(Box<ConstrainedPatternSearchResult>),
    /// Box-only pattern search, for a problem without constraints.
    UnconstrainedPatternSearch(Box<PatternSearchResult>),
    /// Nelder-Mead simplex.
    NelderMead(Box<NelderMeadResult>),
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
/// `success`. `success` is true only for a converged (or threshold) stop at a design whose
/// feasibility was verified. A returned earlier design (`BestFeasibleSelected`) is never a
/// convergence certificate.
#[derive(Clone, Debug)]
pub struct SolveResult {
    /// Returned design; the first planned row when nothing was evaluated.
    pub point: Array1<f64>,
    /// Objective at `point`, or `None` when no design was evaluated (DesignOptPy NaN).
    pub objective_value: Option<f64>,
    /// Status of the returned design after the workflow qualification.
    pub status: OptimizationStatus,
    /// Termination of the solver run, kept when a policy replaces or requalifies the design.
    pub solver_status: OptimizationStatus,
    /// True for a converged or threshold stop at a verified feasible design.
    pub success: bool,
    /// Domain and constraint verdict at `point`, or `None` when it is unavailable.
    pub feasible: Option<bool>,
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
    /// Native record of the solver.
    pub details: SolverDetails,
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
            details,
        }
    }
}

/// Configure the policies that `solve` adds around a solver. The solver itself runs unchanged.
///
/// The field names are the DesignOptPy `solve` keywords. The default adds no policy.
#[derive(Clone, Debug)]
pub struct WorkflowOptions {
    /// Retain every objective and constraint callback call in the result logs. Default false.
    /// Logging changes no design and no count.
    pub log_evaluations: bool,
    /// Retained calls per log: `None` keeps every call, `Some(0)` keeps none. The counters keep
    /// every call.
    pub log_history_limit: Option<usize>,
    /// Return the best feasible design among the start, the retained history, and the final
    /// design. Default false.
    pub return_best_feasible: bool,
    /// Reuse the residuals that history records hold for the best-feasible selection. Default true.
    /// It assumes a deterministic constraint model.
    pub reuse_history_residuals: bool,
    /// A second solver that starts from the returned design. Default `None`.
    pub refinement: Option<PointSolver>,
}

impl Default for WorkflowOptions {
    /// Use the DesignOptPy defaults: no logs, no selection, residual reuse on, no refinement.
    fn default() -> Self {
        Self {
            log_evaluations: false,
            log_history_limit: None,
            return_best_feasible: false,
            reuse_history_residuals: true,
            refinement: None,
        }
    }
}

/// Minimize the objective of a bounded problem with a native or custom solver and workflow policies.
///
/// # Inputs and outputs
///
/// `problem` holds the callbacks, bounds, start rows, integer coordinates, and the total budget.
/// `solver` selects a `PointSolver` variant or a `CustomSolver`. `workflow` selects the policies.
/// The output is one `SolveResult`; its `details` keep the native record of the solver.
///
/// Input errors (`InvalidInput`, before any callback): start rows without one column per design
/// variable or with nonfinite values; integer coordinates that repeat or exceed the dimension; a
/// local solver or CMA-ES without exactly one start row (`"{name} requires one initial design"`);
/// integer coordinates with a solver other than DE, PSO, GA, or sampling
/// (`"{name} does not support integer_variables"`); SLP, augmented Lagrangian, or MMA without
/// constraints (`"{name} requires at least one nonlinear constraint"`); a population, sampling,
/// pattern-search, Nelder-Mead, MMA, or Bayesian solver with an infinite bound (`"{name} requires
/// finite bounds"`); an `evaluation_ledger` in the solver options or
/// `BruteForceOptions::initial_designs` (`"{name} options must not carry {field}; solve owns
/// it"`); the `validate` errors of the options of every phase, the refinement phase included;
/// Bayesian optimization with constraints that select `NonfiniteModelPolicy::Reject`
/// (`"bayesian_optimization requires finite model values"`); and the option values that the
/// domain form of a population solver always rejects, with its messages:
/// an invalid `PopulationFeasibilityOptions::evaluation` policy,
/// `ConstraintSelection::ScalarMerit` for sampling, a merit term or a scalarizer of
/// `evaluation` for sampling, `retain_evaluations` for sampling, a scalarizer for DE, PSO, GA,
/// and CMA-ES, a merit term under
/// `FeasibleFirst` for DE, PSO, GA, and CMA-ES, `ScalarMerit` together with
/// `InfeasibleObjectiveEvaluation::Skip` for DE, PSO, GA, and CMA-ES,
/// `GeneticAlgorithmOptions::reuse_equal_designs`, `InfeasibleObjectiveEvaluation::Skip` for GA
/// and CMA-ES, `BruteForceOptions::lazy_sampling` with explicit sampling points, and, for
/// sampling without explicit points, more start rows than `max_evaluations`
/// (so a sampling refinement with `max_evaluations == 0`). So an invalid refinement option runs no
/// search callback. Checks that need the box or the refinement start (for example velocity-limit
/// lengths, a box-width overflow, or Bayesian start rows outside the box or more than
/// `initial_evaluations`) run when the phase starts, as the DesignOptPy solvers check them.
/// Callback errors propagate unchanged.
///
/// # Algorithm and limits
///
/// - Budget. One ledger holds `problem.evaluation_budget`. Each native phase gets the smaller of
///   its own row cap and the remaining rows (a population or Bayesian phase gets a ledger with the
///   remaining rows), and its rows are charged to the solve ledger. Policy checks reserve their
///   rows on the same ledger, so the budget covers the whole solve. `counts` reports every row.
/// - Logging. `log_evaluations` wraps the objective and the constraint callback of every phase in
///   an `ObjectiveLogger` and a `ConstraintLogger`. Policy checks are not logged. The logs of two
///   phases are merged in call order under `log_history_limit`.
/// - Best-feasible selection. The candidates are the start (with a known objective), each retained
///   history record with a design and its objective, and the final design; a custom solver gives
///   the start and the final design only. A candidate is feasible when its residuals meet the row
///   tolerances and it lies in the bounds and on the integer lattice. With
///   `reuse_history_residuals`, residuals that a record holds (also the witness of the final
///   design) are reused; the other candidates are evaluated in one counted batch. The native
///   reuse covers constrained, pattern-search, and population records, which DesignOptPy cannot
///   reuse, so constraint counts can be lower and designs agree for a deterministic model. The lowest feasible objective wins (the earliest on a
///   tie) when it is strictly lower than the final objective or the final design is infeasible.
///   A replacement reports `BestFeasibleSelected` and `success == false`; `solver_status` keeps the
///   run termination. Its verdict comes from the candidate residuals under a finite budget, and
///   from one counted constraint query at an unlimited budget. A denied selection batch returns an
///   `Evaluation` error with the denial message and runs no callback, as DesignOptPy raises
///   `EvaluationBudgetExceededError` there.
/// - Refinement. The refinement solver starts from the returned design, clipped into the bounds.
///   It is returned only when its verdict is true and (the search verdict is not true, or its
///   objective is at most the search objective). A tie keeps the refinement. A phase without a
///   verdict is checked at its design with one counted constraint query. The phase verdicts only
///   select the phase: the returned design is then qualified once more, as the DesignOptPy
///   workflow boundary does. Its domain test comes first, as for a custom solver below. Under a
///   finite budget, the verified observations of the returned design decide when they all agree.
///   A verified observation is one design row and its residuals, kept after a call when the latest
///   objective call and the latest constraint call had equal design rows; both phases and their
///   checks add them. When the observations disagree (a noisy or stateful model) or none exists,
///   and at an unlimited budget, one counted constraint query decides. So `feasible`, `success`,
///   and an `Infeasible` or `MaxEvaluations` status describe that final check. Both phase results
///   stay; `initial_point` comes from the search phase; counts, iterations, and logs cover both
///   phases and the final check.
/// - Custom solvers. `solve` counts their callback rows on the ledger and passes the remaining
///   rows as `evaluation_budget`. It qualifies the returned design: no query without an objective
///   value; a design outside the bounds or the integer lattice is infeasible without a query; the
///   returned `final_constraints` decide under a finite budget; one counted query decides at an
///   unlimited budget. A converged infeasible design becomes `Infeasible`; a denied query, or a
///   denial that the solver swallowed, gives `MaxEvaluations`. A denial error that the solver
///   propagates is returned as an error.
///
/// A returned earlier design is not a convergence certificate. Success does not certify a global
/// optimum. Native limits: SLP, augmented Lagrangian, and MMA need a nonlinear constraint
/// (DesignOptPy SLP and MMA do not), and `refinement` takes only native solvers.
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
    let ledger = EvaluationLedger::new(problem.evaluation_budget);
    let finite_budget = problem.evaluation_budget.total.is_some();
    let Some(refinement) = &workflow.refinement else {
        let mut result = run_phase(problem, solver, workflow, &ledger, finite_budget)?;
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };

    // Observe every callback call of both phases and of their checks. Under a finite budget the
    // final check reads the verified observations of the returned design, as DesignOptPy does.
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
/// The rules are those of "Refinement" in the rustdoc of `solve`.
fn run_two_phase(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    refinement: &PointSolver,
    workflow: &WorkflowOptions,
    ledger: &EvaluationLedger,
    observations: &RefCell<Observations>,
) -> Result<SolveResult> {
    let finite_budget = problem.evaluation_budget.total.is_some();
    let search = run_phase(problem, solver, workflow, ledger, finite_budget)?;
    let start = problem.bounds.clip(search.point.view())?;
    let starts = std::mem::replace(&mut problem.initial_design, start.insert_axis(Axis(0)));
    let refined = run_phase(
        problem,
        SolverSelection::Native(refinement),
        workflow,
        ledger,
        finite_budget,
    );
    problem.initial_design = starts;
    let refined = refined?;
    let search_verdict = policies::phase_verdict(problem, &search, ledger)?;
    let refinement_verdict = policies::phase_verdict(problem, &refined, ledger)?;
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
        details: SolverDetails::Sequential,
    };
    // Qualify the returned design once more, as the DesignOptPy accounting boundary of the
    // two-phase workflow does. A phase verdict decided only the phase selection. Under a finite
    // budget the verified observations of the returned design decide when they all agree. When
    // they disagree, or none exists, or the budget is unlimited, one counted query decides, so a
    // noisy or stateful model can fail a design that its phase accepted.
    let observed = observations
        .borrow()
        .verdict(combined.point.view(), problem.constraints.as_deref());
    let witness = observed.map_or(Witness::Query, Witness::Known);
    let mut combined =
        policies::qualify_returned_design(problem, combined, ledger, witness, false)?;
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

/// Run one phase: the solver, the requested logging and selection, and custom qualification.
///
/// Output: the phase result. Its `counts` hold the rows and batches that the phase charged to the
/// ledger, its policy checks included, and the derivative counts of the solver.
fn run_phase(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    workflow: &WorkflowOptions,
    ledger: &EvaluationLedger,
    finite_budget: bool,
) -> Result<SolveResult> {
    let started = Instant::now();
    let before = ledger.counts();
    let custom = matches!(solver, SolverSelection::Custom(_));
    let (mut result, objective_log, constraint_log) = if workflow.log_evaluations {
        logged_dispatch(problem, solver, ledger, workflow.log_history_limit)?
    } else {
        (dispatch(problem, solver, ledger)?, None, None)
    };
    let mut replaced = false;
    if workflow.return_best_feasible {
        (result, replaced) = policies::select_best_feasible(
            problem,
            result,
            custom,
            workflow.reuse_history_residuals,
            ledger,
        )?;
    }
    if custom || replaced {
        // A custom solver gives no trusted verdict, and a replaced design has none of its own.
        let witness = if finite_budget {
            Witness::Recorded
        } else {
            Witness::Query
        };
        result = policies::qualify_returned_design(problem, result, ledger, witness, custom)?;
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

/// Run one solver call with logged callbacks and return the result and both logs.
///
/// The loggers wrap the raw callbacks, and the logged constraint source keeps the settings of the
/// problem source. A tolerance that the logged source sizes is copied back to the problem source.
fn logged_dispatch(
    problem: &mut PointProblem<'_, '_>,
    solver: SolverSelection<'_>,
    ledger: &EvaluationLedger,
    limit: Option<usize>,
) -> Result<(SolveResult, Option<ObjectiveLog>, Option<ConstraintLog>)> {
    let settings = problem.constraints.as_ref().map(|c| c.settings());
    let mut objective_logger = ObjectiveLogger::new(&mut *problem.objective, limit);
    let mut constraint_logger = problem
        .constraints
        .as_deref_mut()
        .map(|c| ConstraintLogger::new(c.callback_mut(), limit));
    let mut logged_constraints = constraint_logger
        .as_mut()
        .zip(settings.as_ref())
        .map(|(logger, settings)| settings.bind(logger));
    let mut logged = PointProblem {
        objective: &mut objective_logger,
        constraints: logged_constraints.as_mut(),
        bounds: problem.bounds.clone(),
        initial_design: problem.initial_design.clone(),
        integer_variables: problem.integer_variables.clone(),
        evaluation_budget: problem.evaluation_budget,
    };
    let result = dispatch(&mut logged, solver, ledger);
    drop(logged);
    let learned = logged_constraints
        .as_ref()
        .map(NonlinearConstraints::settings);
    drop(logged_constraints);
    let constraint_log = constraint_logger.map(|logger| logger.history());
    let objective_log = objective_logger.history();
    if let (Some(constraints), Some(learned)) = (problem.constraints.as_deref_mut(), learned) {
        constraints.adopt_rows(&learned);
    }
    Ok((result?, Some(objective_log), constraint_log))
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
        PointSolver::Sqp(options) | PointSolver::Slp(options) => {
            let mut options = options.clone();
            options.common.max_evaluations = capped(options.common.max_evaluations, remaining);
            let quadratic = matches!(solver, PointSolver::Sqp(_));
            run_constrained(problem, |objective, start, bounds, constraints| {
                let callbacks = &mut ConstrainedCallbacks::default();
                if quadratic {
                    sequential_quadratic_programming_with_callbacks(
                        objective,
                        start,
                        bounds,
                        constraints,
                        &options,
                        callbacks,
                        None,
                    )
                } else {
                    sequential_linear_programming_with_callbacks(
                        objective,
                        start,
                        bounds,
                        constraints,
                        &options,
                        callbacks,
                        None,
                    )
                }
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
        PointSolver::DifferentialEvolution(solver) => {
            let mut options = solver.options.clone();
            options.population.evaluation_ledger = Some(phase_ledger(remaining));
            run_population(
                problem,
                name,
                None,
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
                None,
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
                None,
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
        PointSolver::SteepestDescent(solver) => {
            run_gradient(problem, GradientMethod::SteepestDescent, solver, remaining)?
        }
        PointSolver::ConjugateGradient(solver) => run_gradient(
            problem,
            GradientMethod::ConjugateGradient,
            solver,
            remaining,
        )?,
        PointSolver::QuasiNewton(solver) => {
            run_gradient(problem, GradientMethod::QuasiNewton, solver, remaining)?
        }
        PointSolver::ModifiedNewton(solver) => {
            run_gradient(problem, GradientMethod::ModifiedNewton, solver, remaining)?
        }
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
                )?,
                None => trust_region(
                    &mut *problem.objective,
                    start.view(),
                    &problem.bounds,
                    &options,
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
            envelope.details = SolverDetails::TrustRegion(Box::new(result));
            envelope
        }
    };
    ledger.charge(&result.counts);
    Ok(result)
}

/// Run one of the four line-search gradient methods from start row 0 and copy its record.
///
/// With problem constraints, the phase minimizes the merit of `solver.evaluation` through
/// `gradient_method_with_constraints`, with default callbacks and hooks. Without constraints the
/// merit equals the objective, so the plain method runs. The phase row cap is the smaller of
/// `options.max_evaluations` and the remaining rows. The record keeps no residual witness, so
/// `final_constraints` is `None`.
fn run_gradient(
    problem: &mut PointProblem<'_, '_>,
    method: GradientMethod,
    solver: &GradientSolver<LocalOptions>,
    remaining: Option<usize>,
) -> Result<SolveResult> {
    let mut options = solver.options.clone();
    options.max_evaluations = capped(options.max_evaluations, remaining);
    let start = problem.initial_design.row(0).to_owned();
    let objective = &mut *problem.objective;
    let bounds = &problem.bounds;
    let result = match problem.constraints.as_deref_mut() {
        Some(constraints) => gradient_method_with_constraints(
            method,
            objective,
            start.view(),
            bounds,
            constraints,
            &options,
            &solver.evaluation,
            GradientCallbacks::default(),
            GradientMethodHooks::default(),
        )?,
        None => match method {
            GradientMethod::SteepestDescent => steepest_descent(
                objective,
                start.view(),
                bounds,
                &options,
                GradientCallbacks::default(),
            )?,
            GradientMethod::ConjugateGradient => conjugate_gradient(
                objective,
                start.view(),
                bounds,
                &options,
                GradientCallbacks::default(),
                None,
            )?,
            GradientMethod::QuasiNewton => quasi_newton(
                objective,
                start.view(),
                bounds,
                &options,
                GradientCallbacks::default(),
            )?,
            GradientMethod::ModifiedNewton => modified_newton(
                objective,
                start.view(),
                bounds,
                &options,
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
fn run_constrained(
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
    envelope.details = SolverDetails::NelderMead(Box::new(result));
    envelope
}

/// Select the start candidate of a population result, as DesignOptPy sets its start fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartRule {
    /// DE, PSO, GA: the initial member with the smallest violation, then the smallest finite
    /// objective (`None` last), the earliest on a tie.
    BestInitial,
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
    let witness = [
        result.best_feasible.as_ref(),
        result.best_violation.as_ref(),
    ]
    .into_iter()
    .flatten()
    .find(|candidate| candidate.point == point)
    .map(|candidate| candidate.residuals.clone());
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
/// The counters wrap the (possibly logged) callbacks, so a denied call reaches no logger.
fn run_custom(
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
