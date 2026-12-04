//! Native bounded population methods with caller-owned randomness and explicit stopping evidence.
//!
//! Behavior: scalar methods minimize an `Objective`; Pareto search minimizes every column of a
//! `MultiObjective`. All methods need finite box widths, keep fixed coordinates fixed, and draw
//! from a caller-owned random number generator, so a clone of the generator replays a run. The
//! `_with_domain` entry points add physical constraints and integer coordinates to every family.
//!
//! - Differential evolution forms each donor `a + F (b - c)` from three other members, crosses it
//!   with the target, and keeps the trial only on strict improvement.
//! - Particle swarm moves each particle by inertia plus random pulls toward its personal best and
//!   the global best observation.
//! - The genetic algorithm selects parents by fitness, recombines and mutates them, and replaces a
//!   member on improvement or excessive age.
//! - Covariance matrix adaptation (CMA-ES) samples a Gaussian distribution, recombines the best
//!   half, and adapts the step size and the full covariance from evolution paths.
//! - Pareto search ranks members by nondominance fronts and crowding distance, and keeps a separate
//!   archive of nondominated observations.
//! - Direct sampling evaluates uniform, Latin-hypercube, or explicit rows in batches.
//!
//! Theory: these methods compare values only, so they need no derivatives and can leave a local
//! basin. The default constrained comparison is feasible first: a feasible design beats an
//! infeasible one, two feasible designs compare objectives, and two infeasible designs compare their
//! largest tolerance-adjusted excess (Deb's rules). This needs no penalty weight, so objective
//! and residual units never mix; rescaling a residual still changes the infeasible ranking.
//! `ScalarMerit` instead ranks by the merit of an `EvaluationOptions` policy. Integer coordinates
//! are rounded after clipping, so the methods explore the lattice but do not enumerate it.
//! Limits: population spread, a contracted CMA-ES distribution, and an archive stall show agreement
//! or stagnation, not stationarity, global optimality, or a complete Pareto front. Native seeds do
//! not reproduce NumPy samples.
//!
//! ```rust
//! use designopt_core::{DesignBox, Result};
//! use designopt_point::population::{differential_evolution, DifferentialEvolutionOptions};
//! use ndarray::{array, ArrayView1};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0])?;
//! let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
//!     Ok((x[0] - 0.3).powi(2) + (x[1] + 0.5).powi(2))
//! };
//! let mut rng = ChaCha8Rng::seed_from_u64(7);
//! let options = DifferentialEvolutionOptions::default();
//! let result = differential_evolution(
//!     &mut objective, &bounds, None, &mut rng, &options, None,
//! )?;
//! // `status()` is the public status; `as_str()` names the test that stopped the run.
//! println!("{} ({})", result.status.status().as_str(), result.status.as_str());
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result, sample_box, sample_latin_hypercube};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use rand::{Rng, RngCore};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::accounting::{EvaluationBudget, EvaluationLedger, EvaluationReservation};
use crate::constrained::{ConstraintResiduals, ConstraintTolerances, NonlinearConstraints};
use crate::evaluation::{call_objective_rows, objective_channel};
use crate::hypervolume::pareto_hypervolume_with_options;
pub use crate::hypervolume::{HypervolumeOptions, HypervolumeTarget};
use crate::merit::{EvaluationOptions, ObjectiveEvaluation, merit_record};
use crate::{EvaluationCounts, Objective, OptimizationStatus};

/// Decide how a scalar or vector callback's nonfinite observations affect the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidObjectivePolicy {
    /// Return an evaluation error on NaN or either infinity. This is the default.
    Error,
    /// Accept positive-infinite merits as rejected search candidates. Reject NaN and negative infinity.
    PositiveInfinity,
    /// Count the observation, mark it invalid, and rank it after every finite observation.
    /// Callback errors still propagate. Invalid observations never establish convergence.
    Reject,
}

/// Select the design used to fill missing initial rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopulationSampling {
    /// Independent uniform coordinates. This preserves the Python population-method default.
    Uniform,
    /// Randomized Latin hypercube. No maximin refinement is performed.
    LatinHypercube,
}

/// Control optional history independently from the objective-call budget.
#[derive(Debug, Clone)]
pub struct PopulationHistoryOptions {
    /// Retain iteration records. Progress callbacks still run when false.
    pub retain: bool,
    /// Retain iteration one, every multiple of this positive stride, and the latest iteration.
    pub stride: usize,
    /// Optional positive cap on retained records. The newest retained records survive.
    pub limit: Option<usize>,
    /// Include design rows and aligned observations in each iteration record.
    pub populations: bool,
    /// Include the algorithm's mutation, memory, or distribution evidence.
    pub algorithm_details: bool,
}

impl Default for PopulationHistoryOptions {
    fn default() -> Self {
        Self {
            retain: true,
            stride: 1,
            limit: None,
            populations: true,
            algorithm_details: true,
        }
    }
}

/// Shared scalar population controls with a hard total objective and constraint callback-row budget.
#[derive(Debug, Clone)]
pub struct PopulationOptions {
    /// Optional clone-shared total callback-row ledger. None starts an unlimited per-run ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Number of members. Method-specific minimum sizes also apply.
    pub population_size: usize,
    /// Maximum completed generations, excluding initialization.
    pub max_iterations: usize,
    /// Maximum total objective and constraint callback rows, including initialization and invalid
    /// observations. `None` is unlimited, as in DesignOptPy; only generations bound the work.
    pub max_evaluations: Option<usize>,
    /// Optional absolute current-population objective-range tolerance. A set
    /// `convergence_tolerance` replaces it, so the range test is disabled only when both are None.
    pub population_tolerance: Option<f64>,
    /// Policy for nonfinite objective observations.
    pub invalid_objective: InvalidObjectivePolicy,
    /// Override the active default convergence tolerance. None uses the method's default.
    /// A singleton uses best-objective change with tolerance 1e-6; larger populations use their range.
    /// The domain routes also read the replaced range tolerance for `population_spread_satisfied`
    /// and for the qualification of a `PopulationSpread` stop, so a stop and its qualification use
    /// one tolerance.
    pub convergence_tolerance: Option<f64>,
    /// Sampling method for missing initial rows.
    pub sampling: PopulationSampling,
    /// Keep the initial and final evaluated populations in the result.
    pub retain_populations: bool,
    /// Optional diagnostic retention controls.
    pub history: PopulationHistoryOptions,
    /// Optional objective target of differential evolution, particle swarm, and the genetic
    /// algorithm. `None` (the default) and `Some(-inf)` disable it; NaN is an input error; `+inf`
    /// stops at the first acceptable best member. DesignOptPy has the same option name.
    ///
    /// The run stops with `ObjectiveThreshold` when its best member reaches the target. The test
    /// runs after the initial population (not for a fixed box, which stops with its own reason, so
    /// then `n_iterations == 0`), and after each completed generation, after the stop callback
    /// (a stop request keeps priority) and before the convergence test. The plain routes have no
    /// constraints: the best finite objective at or below the target stops them. The domain
    /// routes stop when the incumbent is physically feasible (zero tolerance-adjusted excess,
    /// inside the domain) and its ranked scalar is finite and at or below the target. The ranked
    /// scalar is the objective under `ConstraintSelection::FeasibleFirst` and the candidate
    /// `merit` under `ScalarMerit`, so the target has the units of the ranked scalar. A stop is a
    /// threshold test, not a convergence certificate; the final check still qualifies the design.
    /// CMA-ES and direct sampling build their own internal options with `None`; direct sampling
    /// has `BruteForceOptions::objective_threshold`.
    pub objective_threshold: Option<f64>,
}

impl Default for PopulationOptions {
    /// Use 40 members, 100 generations, no evaluation cap, the objective-range tolerance `1e-5`,
    /// uniform sampling, retained populations and history, and no objective threshold.
    fn default() -> Self {
        Self {
            evaluation_ledger: None,
            population_size: 40,
            max_iterations: 100,
            max_evaluations: None,
            population_tolerance: Some(1e-5),
            convergence_tolerance: None,
            invalid_objective: InvalidObjectivePolicy::Error,
            sampling: PopulationSampling::Uniform,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
            objective_threshold: None,
        }
    }
}

/// Explain ordinary termination without treating a budget stop as success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopulationStop {
    /// Every current scalar observation is finite and its absolute range passed the requested test.
    PopulationSpread,
    /// Successive finite best objectives of a one-member population changed within tolerance.
    BestObjectiveChange,
    /// CMA-ES passed both sampling-scale and offspring-objective-spread tests.
    SamplingSpread,
    /// Every box coordinate is fixed and a finite observation is available.
    FixedBounds,
    /// The best member reached the objective threshold: direct sampling
    /// (`BruteForceOptions::objective_threshold`), or differential evolution, particle swarm, and
    /// the genetic algorithm (`PopulationOptions::objective_threshold`). Pareto search uses it for
    /// its hypervolume target.
    ObjectiveThreshold,
    /// The finite nondominated archive changed by at most `front_tolerance` for the requested number of
    /// generations. This archive stall is the convergence test of Pareto search. It checks only that the
    /// archive stopped changing; it proves neither a complete front nor Pareto stationarity.
    ArchiveStall,
    /// The configured generation count ended.
    MaxIterations,
    /// The next complete generation or sampling batch would exceed the hard call budget.
    MaxEvaluations,
    /// All supplied explicit samples were evaluated. This does not establish convergence.
    SamplesExhausted,
    /// A progress callback requested termination after a completed generation or batch.
    Stopped,
    /// A fixed box had no finite observation from which to report a usable result.
    NoValidObjective,
    /// Genetic selection has no finite objective from which to form weights.
    NoFiniteCandidate,
    /// CMA-ES observed fewer finite offspring than its required positive-weight parent count.
    InsufficientValidOffspring,
    /// Internal arithmetic lost the finite search distribution or movement.
    NumericalError,
}

impl PopulationStop {
    /// Return the public status of this stopping reason, with the names of DesignOptPy.
    /// A convergence test reports `Converged`, and a finished sweep reports `EvaluationsCompleted`.
    /// The Pareto archive stall is the convergence test of Pareto search, so it reports `Converged`.
    /// `as_str` keeps the detail of which test stopped the run, for the `solver_status` field.
    pub fn status(self) -> OptimizationStatus {
        match self {
            Self::PopulationSpread
            | Self::BestObjectiveChange
            | Self::SamplingSpread
            | Self::FixedBounds
            | Self::ArchiveStall => OptimizationStatus::Converged,
            Self::ObjectiveThreshold => OptimizationStatus::ObjectiveThreshold,
            Self::MaxIterations => OptimizationStatus::MaxIterations,
            Self::MaxEvaluations => OptimizationStatus::MaxEvaluations,
            Self::SamplesExhausted => OptimizationStatus::EvaluationsCompleted,
            Self::Stopped => OptimizationStatus::Stopped,
            Self::NoValidObjective | Self::NoFiniteCandidate | Self::InsufficientValidOffspring => {
                OptimizationStatus::NoFiniteCandidate
            }
            Self::NumericalError => OptimizationStatus::NumericalError,
        }
    }

    /// Return the stable lowercase name for this stopping reason.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PopulationSpread => "population_spread",
            Self::BestObjectiveChange => "best_objective_change",
            Self::SamplingSpread => "sampling_spread",
            Self::FixedBounds => "fixed_bounds",
            Self::ObjectiveThreshold => "objective_threshold",
            Self::ArchiveStall => "archive_stall",
            Self::MaxIterations => "max_iterations",
            Self::MaxEvaluations => "max_evaluations",
            Self::SamplesExhausted => "samples_exhausted",
            Self::Stopped => "stopped",
            Self::NoValidObjective => "no_valid_objective",
            Self::NoFiniteCandidate => "no_finite_candidate",
            Self::InsufficientValidOffspring => "insufficient_valid_offspring",
            Self::NumericalError => "numerical_error",
        }
    }

    /// Return whether this reason represents the method's stated convergence or threshold test.
    /// The result additionally requires a finite incumbent or a nonempty Pareto archive.
    /// A spread or archive-stall test checks only that the members or the archive stopped changing;
    /// it proves neither a global minimum, a complete front, nor stationarity.
    pub fn is_convergence(self) -> bool {
        matches!(
            self,
            Self::PopulationSpread
                | Self::BestObjectiveChange
                | Self::SamplingSpread
                | Self::FixedBounds
                | Self::ObjectiveThreshold
                | Self::ArchiveStall
        )
    }
}

/// Evaluated scalar design rows. None marks an invoked but nonfinite objective observation.
#[derive(Debug, Clone)]
pub struct ScalarPopulation {
    /// Finite box-feasible designs, with one design per row.
    pub points: Array2<f64>,
    /// One admitted scalar or explicit invalid marker per row. No unevaluated rows occur.
    pub objectives: Vec<Option<f64>>,
}

/// Optional algorithm evidence for one completed generation.
#[derive(Debug, Clone)]
pub enum PopulationDetails {
    /// Differential mutation sources refer to the population at generation start.
    DifferentialEvolution {
        /// Source population before target replacement.
        starting_population: Array2<f64>,
        /// Three distinct source indices per target, all different from that target.
        donor_indices: Vec<[usize; 3]>,
        /// Base vectors `x_r1`: row `i` is the starting row `donor_indices[i][0]`.
        base_vectors: Array2<f64>,
        /// Difference vectors `x_r2 - x_r3` of each target, before the scaling by
        /// `mutation_factor` and before clipping. Each donor is the clipped (and, in the domain
        /// entry points, projected) `base_vectors + mutation_factor * difference_vectors`, so
        /// `donors` equals that expression wherever it lies inside the box.
        difference_vectors: Array2<f64>,
        /// Coordinate-projected donors before crossover, including declared integer projection.
        donors: Array2<f64>,
        /// Crossover output, including unchanged targets. Domain entry points project integer coordinates.
        trials: Array2<f64>,
        /// Decomposition record of each row of `trials`, in the domain entry points when
        /// `PopulationFeasibilityOptions::retain_evaluations` is true; `None` in the plain route
        /// and when not retained. A trial equal to its target was not evaluated, so its entry is
        /// the target's record, the observation behind its value. A `None` entry marks a skipped
        /// objective or an invoked nonfinite objective under `InvalidObjectivePolicy::Reject`.
        trial_evaluations: Option<Vec<Option<ObjectiveEvaluation>>>,
        /// Per-coordinate crossover decisions, including choices equal to target coordinates.
        donor_coordinates: Array2<bool>,
        /// Uniform draws in `[0, 1)` that crossover compared with `crossover_probability`, one row
        /// per target and one column per coordinate.
        ///
        /// Binomial crossover draws one value per coordinate, and `donor_coordinates` is
        /// `draw < crossover_probability`, except at the forced coordinate. There it is true
        /// without a draw (the comparison short-circuits), so the entry is NaN. Whole-vector
        /// crossover draws one value per target; every coordinate of the row holds it, and the row
        /// takes the donor when it is below `crossover_probability`. Both routes also draw one row
        /// value under binomial crossover, which decides nothing there and is not recorded.
        /// Recording adds no draw, so seeded runs do not change.
        recombination_factors: Array2<f64>,
        /// Forced donor coordinate per target. None applies to explicit whole-vector crossover.
        forced_coordinates: Vec<Option<usize>>,
        /// Accepted target replacements. The original solver requires strict finite scalar improvement.
        /// Domain entry points use the comparison of `PopulationFeasibilityOptions::constraint_selection`.
        accepted: Vec<bool>,
    },
    /// Swarm movement and personal memories use physical design coordinates.
    ParticleSwarm {
        /// Positions before movement.
        starting_population: Array2<f64>,
        /// Actual projected displacements after independent velocity and position clipping.
        velocities: Array2<f64>,
        /// Personal memories used to compute this movement.
        starting_personal_best: Array2<f64>,
        /// Global memory used to compute this movement, or None before any finite observation.
        starting_global_best: Option<Array1<f64>>,
        /// Updated personal memories and aligned observations.
        personal_best: ScalarPopulation,
        /// Strict improvements to personal memories.
        improved: Vec<bool>,
    },
    /// Genetic stages separate parent selection, variation, and age-based survival.
    Genetic {
        /// Source designs used by parent indices.
        starting_population: Array2<f64>,
        /// Nonnegative finite selection weights.
        fitness: Vec<f64>,
        /// Distinct parents within each pair.
        parent_indices: Vec<[usize; 2]>,
        /// Designs after crossover and before mutation.
        offspring: Array2<f64>,
        /// Designs after mutation and before survivor selection.
        candidates: Array2<f64>,
        /// Rows selected for crossover.
        crossed: Vec<bool>,
        /// Uniform draws in `[0, 1)` that decided crossover, one per parent pair in pair order.
        /// Pair `p` crosses when its draw is below `crossover_rate`; it then sets `crossed` of rows
        /// `2p` and `2p + 1` where they exist. Recording adds no draw.
        crossover_factors: Vec<f64>,
        /// Rows selected for mutation.
        mutated: Vec<bool>,
        /// Uniform draws in `[0, 1)` that decided mutation, one per member. Row `i` mutates, and
        /// `mutated[i]` is true, when its draw is below `mutation_rate`. Recording adds no draw.
        mutation_factors: Vec<f64>,
        /// Changed rows that reuse the first equal generation-start population observation. In the
        /// domain route under `reuse_equal_designs`, also the changed rows that reuse a stored
        /// observation of an equal design from an earlier generation or an earlier sibling.
        evaluation_is_reused: Vec<bool>,
        /// Accepted replacements, including non-improving age replacements.
        accepted: Vec<bool>,
        /// Ages after replacement. New members have age one.
        ages: Vec<usize>,
    },
    /// Covariance matrix adaptation evolution strategy (CMA-ES) distribution evidence.
    CovarianceMatrixAdaptation {
        /// Physical coordinate indices included in the normalized distribution.
        free_indices: Vec<usize>,
        /// Physical mean used to generate offspring.
        starting_mean: Array1<f64>,
        /// Updated physical mean. The mean need not have been evaluated.
        mean: Array1<f64>,
        /// Normalized covariance used to generate offspring.
        starting_covariance: Array2<f64>,
        /// Updated normalized covariance.
        covariance: Array2<f64>,
        /// Normalized standard-deviation multiplier used for sampling.
        starting_step_size: f64,
        /// Updated normalized standard-deviation multiplier.
        step_size: f64,
        /// Cumulative mean-step path for the rank-one covariance update.
        covariance_path: Array1<f64>,
        /// Cumulative whitened path for step-size adaptation.
        step_size_path: Array1<f64>,
        /// Selected offspring indices, in increasing objective order.
        selected_indices: Vec<usize>,
        /// Positive normalized logarithmic parent weights.
        recombination_weights: Vec<f64>,
    },
}

/// Scalar incumbent, work counts, and optional population evidence after a completed generation.
#[derive(Debug, Clone)]
pub struct PopulationIteration {
    /// One-based completed generation or batch count.
    pub iteration: usize,
    /// Best finite evaluated design so far, or None when all observations were invalid.
    pub point: Option<Array1<f64>>,
    /// Finite scalar at point, or None when no finite observation exists.
    pub objective_value: Option<f64>,
    /// Total callback invocations, including invalid observations.
    pub evaluations: usize,
    /// Number of nonfinite observations accepted under the Reject policy.
    pub invalid_evaluations: usize,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
    /// Optional evaluated current population.
    pub population: Option<ScalarPopulation>,
    /// Optional algorithm-specific evidence. Sampling has no variation model.
    pub details: Option<PopulationDetails>,
}

/// Observe every completed generation or batch and return true to request termination.
/// No thread-safety bound is required. Retention controls apply to callback records too.
pub type PopulationProgressCallback<'a> = dyn FnMut(&PopulationIteration) -> bool + 'a;

/// Best finite observation, termination evidence, and optional populations/history.
#[derive(Debug, Clone)]
pub struct PopulationResult {
    /// Nominal termination before a shared nested callback denial overrides public status.
    pub solver_status: PopulationStop,
    /// Actual shared callback rows and callback invocations, including nested work.
    pub counts: EvaluationCounts,
    /// Planned projected initial designs, retained independently from evaluated rows.
    pub planned_initial_population: Option<Array2<f64>>,
    /// False means the initial or required final observation was unavailable.
    pub qualification_available: bool,
    /// Best finite observed design, admitted infinite-merit fallback, or planned point when initialization was denied.
    pub point: Option<Array1<f64>>,
    /// Observed scalar at point, including an admitted infinite-merit fallback. None means no selected observation.
    pub objective_value: Option<f64>,
    /// Termination reason. Budget exhaustion never implies convergence.
    pub status: PopulationStop,
    /// True only when a stated convergence/threshold test passed with a finite incumbent.
    pub success: bool,
    /// Whether the selected observed design satisfies the box. Read qualification_available before using this flag.
    pub feasible: bool,
    /// Number of completed generations or sampling batches, independent of history retention.
    pub n_iterations: usize,
    /// Actual callback invocations, including initialization and nonfinite observations.
    pub evaluations: usize,
    /// Count of observations rejected for nonfinite objective values.
    pub invalid_evaluations: usize,
    /// Wall-clock duration in seconds.
    pub elapsed_seconds: f64,
    /// Evaluated initialization rows, optionally retained. It is empty when complete initialization is denied.
    pub initial_population: Option<ScalarPopulation>,
    /// Evaluated final rows, optionally retained.
    pub final_population: Option<ScalarPopulation>,
    /// Optional retained generation or batch records, ordered by iteration.
    pub history: Vec<PopulationIteration>,
    /// Copy of the generator before the first draw of this run, when the generator is a
    /// `ChaCha8Rng`. Passing a clone of it as the generator, with the same inputs, options, and
    /// deterministic callbacks, repeats the run. `None` for another generator type, and for direct
    /// sampling of explicit points, which draws nothing. Native seeds do not reproduce NumPy samples.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Choose binomial crossover by default, or explicitly request whole-vector crossover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferentialCrossover {
    /// Choose the complete donor with the crossover probability, otherwise retain the target.
    WholeVector,
    /// Choose donor coordinates independently and force at least one donor coordinate.
    Binomial,
}

/// Differential-evolution controls. Each target uses three distinct other population rows.
#[derive(Debug, Clone)]
pub struct DifferentialEvolutionOptions {
    /// Population, budget, convergence, and retention controls. At least four members are required.
    pub population: PopulationOptions,
    /// Difference-vector factor in (0, 2]. Project the resulting donor coordinate by coordinate.
    pub mutation_factor: f64,
    /// Probability in `[0, 1]` used by the chosen crossover strategy.
    pub crossover_probability: f64,
    /// Whole-vector or component-wise crossover.
    pub crossover: DifferentialCrossover,
}

impl Default for DifferentialEvolutionOptions {
    fn default() -> Self {
        Self {
            population: PopulationOptions::default(),
            mutation_factor: 0.8,
            crossover_probability: 0.5,
            crossover: DifferentialCrossover::Binomial,
        }
    }
}

impl DifferentialEvolutionOptions {
    /// Reject controls that do not need a box: the history settings, the tolerances, a NaN
    /// `objective_threshold`, the population size (at least four), `mutation_factor` outside
    /// `(0, 2]`, and `crossover_probability` outside `[0, 1]`. Return an input error before any
    /// model work.
    pub fn validate(&self) -> Result<()> {
        if self.population.population_size < 4 {
            return input_error("population_size must be at least 4");
        }
        validate_history(&self.population.history)?;
        for tolerance in [
            self.population.population_tolerance,
            self.population.convergence_tolerance,
        ]
        .into_iter()
        .flatten()
        {
            nonnegative(tolerance, "population tolerance")?;
        }
        validate_objective_threshold(&self.population)?;
        positive(self.mutation_factor, "mutation_factor")?;
        if self.mutation_factor > 2.0 {
            return input_error("mutation_factor must lie in (0, 2]");
        }
        probability(self.crossover_probability, "crossover_probability")
    }
}

/// Minimize a finite scalar over a finite-width box with differential evolution.
///
/// `initial` supplies zero or more feasible design rows. Missing rows use the chosen sampler.
/// Each donor is `a + F*(b-c)` from three distinct rows excluding its target. Clip each coordinate.
/// Default binomial crossover forces one donor coordinate. Only changed trials use objective calls.
/// Strict improvement replaces a target. The entire selected trial batch must fit the remaining
/// budget. Return a finite incumbent when available, counts, stop reason, and optional diagnostics.
/// The caller supplies mutable objective and RNG state. Seeded RNG replay does not reproduce NumPy.
/// A `ChaCha8Rng` generator is copied into `initial_rng_state` before the first draw.
pub fn differential_evolution(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &DifferentialEvolutionOptions,
    mut progress: Option<&mut PopulationProgressCallback<'_>>,
) -> Result<PopulationResult> {
    validate_population(bounds, initial, &options.population, 4)?;
    options.validate()?;
    let mut run = ScalarRun::new(objective, &options.population);
    run.initial_rng_state = copy_rng_state(&*rng);
    let mut state = initialize(bounds, initial, rng, &mut run)?;
    let initial_state = state.clone();
    let n = options.population.population_size;
    let d = bounds.dimension();
    let mut status = initial_stop(bounds, &state, &run, n);
    if status.is_none() {
        status = Some(PopulationStop::MaxIterations);
        for iteration in 1..=options.population.max_iterations {
            let starting = state.points.clone();
            let mut donors = starting.clone();
            let mut trials = starting.clone();
            let mut sources = Vec::with_capacity(n);
            let mut mask = Array2::from_elem((n, d), false);
            // The crossover draws; NaN marks a coordinate without a draw.
            let mut factors = Array2::from_elem((n, d), f64::NAN);
            let mut evaluate = vec![false; n];
            let mut forced_coordinates = Vec::with_capacity(n);
            for row in 0..n {
                let indices = distinct_three_excluding(n, row, rng);
                let [a, b, c] = indices;
                sources.push(indices);
                let factor = options.mutation_factor;
                for column in 0..d {
                    let difference = starting[(b, column)] - starting[(c, column)];
                    donors[(row, column)] = (starting[(a, column)] + factor * difference)
                        .clamp(bounds.lower()[column], bounds.upper()[column]);
                }
                // Both strategies draw the row value; only whole-vector crossover reads it.
                let row_draw = rng.random::<f64>();
                let whole = row_draw < options.crossover_probability;
                let forced = if options.crossover == DifferentialCrossover::Binomial {
                    Some(rng.random_range(0..d))
                } else {
                    None
                };
                forced_coordinates.push(forced);
                for column in 0..d {
                    let use_donor = match options.crossover {
                        DifferentialCrossover::WholeVector => {
                            factors[(row, column)] = row_draw;
                            whole
                        }
                        // The forced coordinate takes the donor without a draw.
                        DifferentialCrossover::Binomial => {
                            forced == Some(column) || {
                                let draw = rng.random::<f64>();
                                factors[(row, column)] = draw;
                                draw < options.crossover_probability
                            }
                        }
                    };
                    mask[(row, column)] = use_donor;
                    if use_donor {
                        trials[(row, column)] = donors[(row, column)];
                    }
                }
                evaluate[row] = trials.row(row) != starting.row(row);
            }
            let changed: Vec<usize> = (0..n).filter(|&row| evaluate[row]).collect();
            if !run.fits(changed.len()) {
                status = Some(PopulationStop::MaxEvaluations);
                break;
            }
            // The changed trials are independent, so they form one objective batch.
            let values = run.evaluate_rows(trials.select(Axis(0), &changed).view())?;
            let mut accepted = vec![false; n];
            for (&row, value) in changed.iter().zip(values) {
                if better(value, state.objectives[row]) {
                    state.points.row_mut(row).assign(&trials.row(row));
                    state.objectives[row] = value;
                    accepted[row] = true;
                }
            }
            let details = options.population.history.algorithm_details.then(|| {
                let (base_vectors, difference_vectors) = mutation_vectors(&starting, &sources);
                PopulationDetails::DifferentialEvolution {
                    starting_population: starting,
                    donor_indices: sources,
                    base_vectors,
                    difference_vectors,
                    donors,
                    trials,
                    trial_evaluations: None,
                    donor_coordinates: mask,
                    recombination_factors: factors,
                    forced_coordinates,
                    accepted,
                }
            });
            if run.record(iteration, &state, details, &mut progress) {
                status = Some(PopulationStop::Stopped);
                break;
            }
            if run.threshold_reached() {
                status = Some(PopulationStop::ObjectiveThreshold);
                break;
            }
            if default_population_converged(
                &state.objectives,
                None,
                run.best.as_ref().map(|(_, value)| *value),
                &options.population,
            ) {
                status = Some(if state.objectives.len() == 1 {
                    PopulationStop::BestObjectiveChange
                } else {
                    PopulationStop::PopulationSpread
                });
                break;
            }
        }
    }
    Ok(run.finish(initial_state, state, status.unwrap(), bounds))
}

/// Choose how swarm cognitive and social weights vary between particles and coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwarmCoefficients {
    /// Use the configured weights directly as an explicit deterministic alternative.
    Fixed,
    /// Draw independent signed weights per particle and coordinate from `[-weight, weight]`.
    SignedUniform,
    /// Draw independent nonnegative weights per particle and coordinate from `[0, weight]`. This is the default.
    PositiveUniform,
}

/// Bound velocity components using fractions of the corresponding design widths.
#[derive(Debug, Clone)]
pub enum VelocityBounds {
    /// One finite nonnegative magnitude for every coordinate.
    Magnitude(f64),
    /// One finite nonnegative magnitude per coordinate.
    PerCoordinate(Array1<f64>),
    /// Finite ordered lower and upper velocity limits, each with one entry per coordinate.
    Explicit {
        lower: Array1<f64>,
        upper: Array1<f64>,
    },
}

/// Swarm controls. The default uses ten particles and independent uniform coordinate attraction factors.
#[derive(Debug, Clone)]
pub struct ParticleSwarmOptions {
    /// Population, call budget, objective-spread test, and diagnostics.
    pub population: PopulationOptions,
    /// Nonnegative finite weight on the preceding displacement.
    pub inertia: f64,
    /// Nonnegative finite weight on displacement toward personal memory.
    pub cognitive: f64,
    /// Nonnegative finite weight on displacement toward global memory.
    pub social: f64,
    /// Select fixed, signed random, or nonnegative random memory weights.
    pub coefficients: SwarmCoefficients,
    /// Velocity limits as fractions of each box width. The default fraction is 0.2.
    /// Fixed coordinates override these limits with zero velocity.
    pub velocity_bounds: VelocityBounds,
}

impl Default for ParticleSwarmOptions {
    /// Return 10 particles, inertia 0.7298, cognitive and social weights 1.49618 with positive-uniform draws,
    /// and a velocity limit of 0.2 times each coordinate width.
    fn default() -> Self {
        Self {
            population: PopulationOptions {
                population_size: 10,
                ..PopulationOptions::default()
            },
            inertia: 0.7298,
            cognitive: 1.49618,
            social: 1.49618,
            coefficients: SwarmCoefficients::PositiveUniform,
            velocity_bounds: VelocityBounds::Magnitude(0.2),
        }
    }
}

impl ParticleSwarmOptions {
    /// Reject controls that do not need a box: the population size (at least one), the history
    /// settings, the tolerances, a negative or nonfinite `inertia`, `cognitive`, or `social`
    /// weight, and velocity limits that are negative, nonfinite, or unordered. Return an input
    /// error before any model work. The solver also checks the box widths, the initial rows, and
    /// the velocity-limit lengths against the box.
    pub fn validate(&self) -> Result<()> {
        validate_population_controls(&self.population, 1)?;
        nonnegative(self.inertia, "inertia")?;
        nonnegative(self.cognitive, "cognitive")?;
        nonnegative(self.social, "social")?;
        match &self.velocity_bounds {
            VelocityBounds::Magnitude(value) => nonnegative(*value, "velocity magnitude"),
            VelocityBounds::PerCoordinate(values) => values
                .iter()
                .try_for_each(|value| nonnegative(*value, "velocity magnitude")),
            VelocityBounds::Explicit { lower, upper } => {
                if lower.len() != upper.len()
                    || lower
                        .iter()
                        .zip(upper)
                        .any(|(a, b)| !a.is_finite() || !b.is_finite() || a > b)
                {
                    return input_error(
                        "explicit velocity bounds must be finite ordered dimension vectors",
                    );
                }
                Ok(())
            }
        }
    }
}

/// Minimize a scalar with bounded particle motion and remembered best designs.
///
/// Inputs are a mutable scalar objective, finite-width box, optional feasible initial rows,
/// caller-owned RNG, options, and optional progress callback. Return the best finite observation,
/// counts, stop reason, and optional histories. Memory updates require strict improvement.
/// Each velocity combines inertia, personal memory, and global memory. Clip its components,
/// clip proposed coordinates to the box, and zero only velocity components that crossed a bound.
/// The global incumbent can be absent from the final current population. A complete moved swarm
/// must fit the remaining evaluation budget. Objective spread is not a stationarity certificate.
/// A `ChaCha8Rng` generator is copied into `initial_rng_state` before the first draw.
pub fn particle_swarm(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParticleSwarmOptions,
    progress: Option<&mut PopulationProgressCallback<'_>>,
) -> Result<PopulationResult> {
    particle_swarm_with_velocity_sampling(objective, bounds, initial, rng, options, None, progress)
}

/// Minimize a scalar with an optional initial-velocity sampler.
/// The sampler receives physical velocity limits, particle count, and the caller's random stream.
/// It returns finite aligned rows inside those limits. Zero iterations never call it.
/// Other inputs, output evidence, and finite-box assumptions follow particle_swarm.
#[allow(clippy::too_many_arguments)]
pub fn particle_swarm_with_velocity_sampling(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParticleSwarmOptions,
    mut velocity_sampling: Option<&mut PopulationSamplingCallback<'_>>,
    mut progress: Option<&mut PopulationProgressCallback<'_>>,
) -> Result<PopulationResult> {
    validate_population(bounds, initial, &options.population, 1)?;
    nonnegative(options.inertia, "inertia")?;
    nonnegative(options.cognitive, "cognitive")?;
    nonnegative(options.social, "social")?;
    let (mut velocity_lower, mut velocity_upper) =
        velocity_limits(&options.velocity_bounds, bounds)?;
    // Fixed coordinates cannot move. Remove their velocity before componentwise motion.
    for column in 0..bounds.dimension() {
        if bounds.lower()[column] == bounds.upper()[column] {
            velocity_lower[column] = 0.0;
            velocity_upper[column] = 0.0;
        }
    }
    let mut run = ScalarRun::new(objective, &options.population);
    run.initial_rng_state = copy_rng_state(&*rng);
    let mut state = initialize(bounds, initial, rng, &mut run)?;
    let initial_state = state.clone();
    let n = options.population.population_size;
    let d = bounds.dimension();
    let mut status = initial_stop(bounds, &state, &run, n);
    if status.is_none() {
        let mut personal = state.clone();
        let mut velocities = initialize_swarm_velocities(
            &velocity_lower,
            &velocity_upper,
            n,
            options.population.max_iterations,
            rng,
            &mut velocity_sampling,
        )?;
        status = Some(PopulationStop::MaxIterations);
        for iteration in 1..=options.population.max_iterations {
            let previous_best = run.best.as_ref().map(|(_, value)| *value);
            if !run.fits(n) {
                status = Some(PopulationStop::MaxEvaluations);
                break;
            }
            let starting = state.points.clone();
            let starting_personal = personal.points.clone();
            let starting_global = run.best.as_ref().map(|(point, _)| point.clone());
            let mut moved = starting.clone();
            let mut displacement = Array2::zeros((n, d));
            let mut movement_finite = true;
            for row in 0..n {
                for column in 0..d {
                    let c = draw_swarm_weight(options.cognitive, options.coefficients, rng);
                    let s = draw_swarm_weight(options.social, options.coefficients, rng);
                    let cognitive = if personal.objectives[row].is_some() {
                        c * (personal.points[(row, column)] - starting[(row, column)])
                    } else {
                        0.0
                    };
                    let social = starting_global
                        .as_ref()
                        .map_or(0.0, |point| s * (point[column] - starting[(row, column)]));
                    let velocity = options.inertia * velocities[(row, column)] + cognitive + social;
                    if velocity.is_nan() {
                        movement_finite = false;
                        break;
                    }
                    velocities[(row, column)] =
                        velocity.clamp(velocity_lower[column], velocity_upper[column]);
                }
                if !movement_finite {
                    break;
                }
                for column in 0..d {
                    let trial = starting[(row, column)] + velocities[(row, column)];
                    moved[(row, column)] =
                        trial.clamp(bounds.lower()[column], bounds.upper()[column]);
                    if trial < bounds.lower()[column] || trial > bounds.upper()[column] {
                        velocities[(row, column)] = 0.0;
                    }
                    displacement[(row, column)] = moved[(row, column)] - starting[(row, column)];
                }
            }
            if !movement_finite {
                status = Some(PopulationStop::NumericalError);
                break;
            }
            // The moved particles are independent, so they form one objective batch.
            let values = run.evaluate_rows(moved.view())?;
            let mut improved = vec![false; n];
            for (row, improved_row) in improved.iter_mut().enumerate() {
                if better(values[row], personal.objectives[row]) {
                    personal.points.row_mut(row).assign(&moved.row(row));
                    personal.objectives[row] = values[row];
                    *improved_row = true;
                }
            }
            state = ScalarPopulation {
                points: moved,
                objectives: values,
            };
            let details = options.population.history.algorithm_details.then(|| {
                PopulationDetails::ParticleSwarm {
                    starting_population: starting,
                    velocities: displacement,
                    starting_personal_best: starting_personal,
                    starting_global_best: starting_global,
                    personal_best: personal.clone(),
                    improved,
                }
            });
            if run.record(iteration, &state, details, &mut progress) {
                status = Some(PopulationStop::Stopped);
                break;
            }
            if run.threshold_reached() {
                status = Some(PopulationStop::ObjectiveThreshold);
                break;
            }
            if default_population_converged(
                &state.objectives,
                previous_best,
                run.best.as_ref().map(|(_, value)| *value),
                &options.population,
            ) {
                status = Some(if state.objectives.len() == 1 {
                    PopulationStop::BestObjectiveChange
                } else {
                    PopulationStop::PopulationSpread
                });
                break;
            }
        }
    }
    Ok(run.finish(initial_state, state, status.unwrap(), bounds))
}

/// Produce checked per-coordinate physical velocity limits from the named input representation.
fn velocity_limits(
    value: &VelocityBounds,
    bounds: &DesignBox,
) -> Result<(Array1<f64>, Array1<f64>)> {
    let dimension = bounds.dimension();
    let (mut lower, mut upper) = match value {
        VelocityBounds::Magnitude(value) => {
            nonnegative(*value, "velocity magnitude")?;
            (
                Array1::from_elem(dimension, -*value),
                Array1::from_elem(dimension, *value),
            )
        }
        VelocityBounds::PerCoordinate(values) => {
            if values.len() != dimension {
                return input_error("velocity magnitudes must match the box dimension");
            }
            for value in values {
                nonnegative(*value, "velocity magnitude")?;
            }
            (-values, values.clone())
        }
        VelocityBounds::Explicit { lower, upper } => {
            if lower.len() != dimension
                || upper.len() != dimension
                || lower
                    .iter()
                    .zip(upper)
                    .any(|(a, b)| !a.is_finite() || !b.is_finite() || a > b)
            {
                return input_error(
                    "explicit velocity bounds must be finite ordered dimension vectors",
                );
            }
            (lower.clone(), upper.clone())
        }
    };
    for column in 0..dimension {
        let width = bounds.upper()[column] - bounds.lower()[column];
        lower[column] *= width;
        upper[column] *= width;
        if !lower[column].is_finite() || !upper[column].is_finite() {
            return input_error(
                "velocity fractions require finite physical limits after width scaling",
            );
        }
    }
    Ok((lower, upper))
}

/// Draw one independent coordinate memory weight for a particle, using the selected strategy.
fn draw_swarm_weight(weight: f64, strategy: SwarmCoefficients, rng: &mut impl Rng) -> f64 {
    match strategy {
        SwarmCoefficients::Fixed => weight,
        SwarmCoefficients::SignedUniform => (2.0 * rng.random::<f64>() - 1.0) * weight,
        SwarmCoefficients::PositiveUniform => rng.random::<f64>() * weight,
    }
}

/// Draw or request finite physical initial velocities only when at least one swarm update follows.
/// The sampler must return count rows inside the inclusive velocity box, with one column per coordinate.
fn initialize_swarm_velocities(
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    count: usize,
    iterations: usize,
    rng: &mut impl Rng,
    sampler: &mut Option<&mut PopulationSamplingCallback<'_>>,
) -> Result<Array2<f64>> {
    if iterations == 0 {
        return Ok(Array2::zeros((count, lower.len())));
    }
    let limits = DesignBox::new(lower.clone(), upper.clone())?;
    let velocities = if let Some(callback) = sampler.as_mut() {
        callback(&limits, count, rng)?
    } else {
        sample_box(&limits, count, rng)?
    };
    if velocities.dim() != (count, lower.len())
        || velocities.rows().into_iter().any(|row| {
            row.iter()
                .enumerate()
                .any(|(j, value)| !value.is_finite() || *value < lower[j] || *value > upper[j])
        })
    {
        return input_error(
            "velocity sampler must return one finite row per particle inside the velocity limits",
        );
    }
    Ok(velocities)
}

/// Map finite objectives and positive-infinite rejection merits to fitness in `[0,1]`.
/// Require one finite objective and a finite nonnegative exponent. Rejected rows receive zero.
/// Equal finite values receive one. Exponent zero gives every finite row weight one.
pub fn normalized_fitness(objectives: ArrayView1<'_, f64>, exponent: f64) -> Result<Array1<f64>> {
    nonnegative(exponent, "fitness exponent")?;
    if objectives
        .iter()
        .any(|x| x.is_nan() || *x == f64::NEG_INFINITY)
        || !objectives.iter().any(|x| x.is_finite())
    {
        return input_error(
            "normalized fitness requires finite values or positive infinity, with at least one finite value",
        );
    }
    let values: Vec<_> = objectives
        .iter()
        .map(|&x| x.is_finite().then_some(x))
        .collect();
    Ok(Array1::from_vec(genetic_fitness(
        &values,
        GeneticFitness::Normalized { exponent },
    )))
}

/// Return `min(objectives)/objectives` for finite strictly positive original scalars.
/// The common positive scale avoids reciprocal overflow. Empty input returns an empty vector.
pub fn inverse_fitness(objectives: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    if objectives.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return input_error(
            "inverse fitness requires finite strictly positive original objectives",
        );
    }
    let minimum = objectives.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(objectives.mapv(|x| minimum / x))
}

/// Draw weighted zero-based parent pairs with distinct members within each pair.
/// Inputs are finite nonnegative weights with at least one positive value, an optional pair count,
/// and explicit randomness. None uses floor(n/2). Rescaling avoids sum overflow.
/// If excluding the first parent removes all positive weight, draw the second uniformly.
pub fn roulette_wheel_selection(
    fitness: ArrayView1<'_, f64>,
    pairs: Option<usize>,
    rng: &mut (impl Rng + ?Sized),
) -> Result<Vec<[usize; 2]>> {
    let count = pairs.unwrap_or(fitness.len() / 2);
    if fitness.is_empty()
        || fitness.iter().any(|x| !x.is_finite() || *x < 0.0)
        || !fitness.iter().any(|x| *x > 0.0)
        || (count > 0 && fitness.len() < 2)
    {
        return input_error(
            "roulette selection requires finite nonnegative weights with positive mass and two members for nonempty pairs",
        );
    }
    validate_matrix_size(count, 2)?;
    let weights = fitness.to_vec();
    Ok((0..count)
        .map(|_| {
            let a = select_parent(&weights, None, GeneticSelection::RouletteWheel, rng);
            [
                a,
                select_parent(&weights, Some(a), GeneticSelection::RouletteWheel, rng),
            ]
        })
        .collect())
}

/// Validate paired finite design matrices before standalone genetic crossover.
/// Empty row sets are valid; both matrices must have the same positive coordinate count.
fn validate_paired_parents(one: ArrayView2<'_, f64>, two: ArrayView2<'_, f64>) -> Result<()> {
    if one.dim() != two.dim()
        || one.ncols() == 0
        || one.iter().chain(two.iter()).any(|x| !x.is_finite())
    {
        return input_error(
            "crossover requires matching finite parent matrices with at least one coordinate",
        );
    }
    Ok(())
}

/// Return complementary convex parent averages for matching finite parent matrices.
/// Draw one factor per pair from the explicit generator. Return two matrices of the input shape.
pub fn arithmetic_crossover(
    one: ArrayView2<'_, f64>,
    two: ArrayView2<'_, f64>,
    rng: &mut (impl Rng + ?Sized),
) -> Result<(Array2<f64>, Array2<f64>)> {
    validate_paired_parents(one, two)?;
    let mut a = one.to_owned();
    let mut b = two.to_owned();
    for i in 0..one.nrows() {
        let factor = rng.random::<f64>();
        for j in 0..one.ncols() {
            a[(i, j)] = factor * one[(i, j)] + (1.0 - factor) * two[(i, j)];
            b[(i, j)] = factor * two[(i, j)] + (1.0 - factor) * one[(i, j)];
        }
    }
    Ok((a, b))
}

/// Return matching finite child matrices by exchanging each paired coordinate with probability one-half.
/// Use the explicit generator. Every returned coordinate equals one of its two parental coordinates.
pub fn variable_exchange_crossover(
    one: ArrayView2<'_, f64>,
    two: ArrayView2<'_, f64>,
    rng: &mut (impl Rng + ?Sized),
) -> Result<(Array2<f64>, Array2<f64>)> {
    validate_paired_parents(one, two)?;
    let mut a = one.to_owned();
    let mut b = two.to_owned();
    for i in 0..one.nrows() {
        for j in 0..one.ncols() {
            if rng.random::<bool>() {
                a[(i, j)] = two[(i, j)];
                b[(i, j)] = one[(i, j)];
            }
        }
    }
    Ok((a, b))
}

/// Copy the fitter parent and extrapolate another child away from the worse parent.
/// Inputs are matching finite parent matrices, aligned finite fitness vectors, and explicit randomness.
/// Higher fitness wins; ties favor parent two. Return original-shape finite children or an overflow error.
pub fn heuristic_crossover(
    one: ArrayView2<'_, f64>,
    two: ArrayView2<'_, f64>,
    fitness_one: ArrayView1<'_, f64>,
    fitness_two: ArrayView1<'_, f64>,
    rng: &mut (impl Rng + ?Sized),
) -> Result<(Array2<f64>, Array2<f64>)> {
    validate_paired_parents(one, two)?;
    if fitness_one.len() != one.nrows()
        || fitness_two.len() != one.nrows()
        || fitness_one
            .iter()
            .chain(fitness_two.iter())
            .any(|x| !x.is_finite())
    {
        return input_error(
            "heuristic crossover requires finite fitness aligned with parent pairs",
        );
    }
    let mut a = one.to_owned();
    let mut b = two.to_owned();
    for i in 0..one.nrows() {
        let factor = rng.random::<f64>();
        let (best, worst) = if fitness_one[i] > fitness_two[i] {
            (one.row(i), two.row(i))
        } else {
            (two.row(i), one.row(i))
        };
        for j in 0..one.ncols() {
            a[(i, j)] = best[j];
            b[(i, j)] = best[j] + factor * (best[j] - worst[j]);
        }
    }
    if b.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::Numerical(
            "heuristic crossover extrapolation overflowed".into(),
        ));
    }
    Ok((a, b))
}

/// Replace one random coordinate per finite parent row with a uniform bounded value.
/// Inputs are a dimension-matched matrix, finite box, and explicit generator. Return an independent
/// matrix of the same shape. Empty row sets are valid. Other coordinates remain unchanged.
pub fn uniform_mutation(
    parents: ArrayView2<'_, f64>,
    bounds: &DesignBox,
    rng: &mut (impl Rng + ?Sized),
) -> Result<Array2<f64>> {
    coordinate_mutation(parents, bounds, rng, false)
}

/// Move one random coordinate per finite parent row to either box endpoint with equal probability.
/// Inputs and output shapes follow uniform_mutation. Empty row sets remain empty.
pub fn boundary_mutation(
    parents: ArrayView2<'_, f64>,
    bounds: &DesignBox,
    rng: &mut (impl Rng + ?Sized),
) -> Result<Array2<f64>> {
    coordinate_mutation(parents, bounds, rng, true)
}

/// Apply finite one-coordinate uniform or endpoint mutation with explicit randomness.
fn coordinate_mutation(
    parents: ArrayView2<'_, f64>,
    bounds: &DesignBox,
    rng: &mut (impl Rng + ?Sized),
    boundary: bool,
) -> Result<Array2<f64>> {
    if parents.ncols() != bounds.dimension() || parents.iter().any(|x| !x.is_finite()) {
        return input_error("mutation requires finite parent rows matching the box dimension");
    }
    let mut children = parents.to_owned();
    for mut row in children.rows_mut() {
        let j = rng.random_range(0..bounds.dimension());
        row[j] = if boundary {
            if rng.random::<bool>() {
                bounds.upper()[j]
            } else {
                bounds.lower()[j]
            }
        } else {
            let factor = rng.random::<f64>();
            bounds.lower()[j] * (1.0 - factor) + bounds.upper()[j] * factor
        };
    }
    Ok(children)
}

/// Convert minimization observations to parent-selection weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeneticFitness {
    /// Map best to one and worst to zero, then apply a finite positive exponent.
    Normalized { exponent: f64 },
    /// Assign finite rows descending rank weights. Stable ties retain source order.
    Rank,
}

/// Select distinct parents within each pair. Different pairs may repeat members.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneticSelection {
    /// Sample proportional to nonnegative fitness. Exclude the first parent from the second draw.
    RouletteWheel,
    /// Draw this positive number of candidates with replacement and keep the fittest.
    Tournament { size: usize },
}

/// Choose how selected parent pairs form two offspring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneticCrossover {
    /// Copy the fitter parent and extrapolate another child away from the worse parent.
    Heuristic,
    /// Draw complementary convex averages using one factor per pair.
    Arithmetic,
    /// Exchange each coordinate independently with probability one-half.
    VariableExchange,
}

/// Choose how each mutation-selected individual changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeneticMutation {
    /// Replace one random coordinate uniformly within its bounds. This is the Python default.
    UniformCoordinate,
    /// Perturb every free coordinate with a normal draw, scaled by its width, then clip to bounds.
    Gaussian { relative_scale: f64 },
}

/// Genetic operators and age limits. Defaults preserve Python's operator choices.
#[derive(Debug, Clone)]
pub struct GeneticAlgorithmOptions {
    /// Population, budget, convergence, and diagnostic controls. At least two members are required.
    pub population: PopulationOptions,
    /// Per-parent-pair crossover probability in `[0, 1]`.
    pub crossover_rate: f64,
    /// Per-individual mutation probability in `[0, 1]`.
    pub mutation_rate: f64,
    /// Replace a member when its incremented age exceeds this value, if its trial is finite.
    pub maximum_population_age: usize,
    /// Objective-to-selection-weight strategy.
    pub fitness: GeneticFitness,
    /// Parent-pair selection strategy.
    pub selection: GeneticSelection,
    /// Offspring construction strategy.
    pub crossover: GeneticCrossover,
    /// Per-selected-individual mutation strategy.
    pub mutation: GeneticMutation,
    /// Reuse the observation of every design evaluated earlier in the run. Default: false.
    ///
    /// The default reuses only the observations of the generation-start rows. With this switch,
    /// the scalar `genetic_algorithm` also keeps every evaluated design by the exact bit pattern
    /// of its coordinates. A changed proposal equal to a stored design, or to an earlier sibling
    /// of its own batch, then takes that observation without an objective call, and
    /// `evaluation_is_reused` marks it. Evaluation draws no random numbers, so a deterministic
    /// objective gives the same search path with fewer calls. Tradeoff: the reuse assumes a
    /// deterministic objective, a budget-limited run continues further, and memory grows with the
    /// number of distinct designs. The domain form reads
    /// `PopulationFeasibilityOptions::reuse_equal_designs` instead and rejects this switch.
    pub reuse_equal_designs: bool,
}

impl Default for GeneticAlgorithmOptions {
    fn default() -> Self {
        Self {
            population: PopulationOptions::default(),
            crossover_rate: 1.0,
            mutation_rate: 0.5,
            maximum_population_age: 10,
            fitness: GeneticFitness::Normalized { exponent: 1.0 },
            selection: GeneticSelection::RouletteWheel,
            crossover: GeneticCrossover::Heuristic,
            mutation: GeneticMutation::UniformCoordinate,
            reuse_equal_designs: false,
        }
    }
}

impl GeneticAlgorithmOptions {
    /// Reject controls that do not need a box: the population size (at least one), the history
    /// settings, the tolerances, `crossover_rate` or `mutation_rate` outside `[0, 1]`, a negative
    /// or nonfinite normalized-fitness exponent, a zero tournament size, and a negative or
    /// nonfinite Gaussian mutation scale. Return an input error before any model work. The domain
    /// entry points also reject `reuse_equal_designs` and an objective skip at infeasible designs.
    pub fn validate(&self) -> Result<()> {
        validate_population_controls(&self.population, 1)?;
        probability(self.crossover_rate, "crossover_rate")?;
        probability(self.mutation_rate, "mutation_rate")?;
        if let GeneticFitness::Normalized { exponent } = self.fitness {
            nonnegative(exponent, "fitness exponent")?;
        }
        if self.selection == (GeneticSelection::Tournament { size: 0 }) {
            return input_error("tournament size must be positive");
        }
        if let GeneticMutation::Gaussian { relative_scale } = self.mutation {
            nonnegative(relative_scale, "mutation relative_scale")?;
        }
        Ok(())
    }
}

/// Minimize a scalar with fitness selection, crossover, mutation, and age-based survival.
///
/// Inputs are a mutable objective, finite-width box, optional feasible initial rows, mutable RNG,
/// options, and optional progress callback. Return the global finite incumbent, counts, stop reason,
/// and optional population/operator records. The incumbent survives non-improving age replacements.
/// Selected projected proposals reuse the first equal generation-start observation. By default,
/// new siblings and designs of earlier generations are not cached; `reuse_equal_designs` caches them.
/// Form floor(n/2) pairs;
/// an odd final slot remains available for mutation. Evaluate a complete variation batch or stop
/// before it. A nonfinite objective is an error by default, as in every other method.
/// Under an explicit `PositiveInfinity` policy, age replacement can accept a rejection merit. A population with no finite member stops.
/// A `ChaCha8Rng` generator is copied into `initial_rng_state` before the first draw.
pub fn genetic_algorithm(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &GeneticAlgorithmOptions,
    mut progress: Option<&mut PopulationProgressCallback<'_>>,
) -> Result<PopulationResult> {
    validate_population(bounds, initial, &options.population, 1)?;
    probability(options.crossover_rate, "crossover_rate")?;
    probability(options.mutation_rate, "mutation_rate")?;
    if let GeneticFitness::Normalized { exponent } = options.fitness {
        nonnegative(exponent, "fitness exponent")?;
    }
    if options.selection == (GeneticSelection::Tournament { size: 0 }) {
        return input_error("tournament size must be positive");
    }
    if let GeneticMutation::Gaussian { relative_scale } = options.mutation {
        nonnegative(relative_scale, "mutation relative_scale")?;
    }
    let mut run = ScalarRun::new(objective, &options.population);
    run.initial_rng_state = copy_rng_state(&*rng);
    let mut state = initialize(bounds, initial, rng, &mut run)?;
    let initial_state = state.clone();
    let n = options.population.population_size;
    let d = bounds.dimension();
    // With `reuse_equal_designs`, the first observation of every evaluated design, by design key.
    let mut observations: Option<HashMap<Vec<u64>, Option<f64>>> =
        options.reuse_equal_designs.then(|| {
            let mut stored = HashMap::new();
            for (row, value) in state.points.rows().into_iter().zip(&state.objectives) {
                stored.entry(owned_design_key(row)).or_insert(*value);
            }
            stored
        });
    let mut status = initial_stop(bounds, &state, &run, n);
    if status.is_none() {
        let mut ages = vec![1usize; n];
        status = Some(PopulationStop::MaxIterations);
        for iteration in 1..=options.population.max_iterations {
            if !state
                .objectives
                .iter()
                .any(|value| value.is_some_and(f64::is_finite))
            {
                status = Some(PopulationStop::NoFiniteCandidate);
                break;
            }
            let previous_best = run.best.as_ref().map(|(_, value)| *value);
            let previous_values = state.objectives.clone();
            let fitness = genetic_fitness(&state.objectives, options.fitness);
            let starting = state.points.clone();
            let mut offspring = starting.clone();
            let mut parents = Vec::with_capacity(n / 2);
            let mut crossed = vec![false; n];
            let mut crossover_factors = Vec::with_capacity(n / 2);
            for pair in 0..n / 2 {
                let a = select_parent(&fitness, None, options.selection, rng);
                let b = select_parent(&fitness, Some(a), options.selection, rng);
                parents.push([a, b]);
                let draw = rng.random::<f64>();
                crossover_factors.push(draw);
                if draw < options.crossover_rate {
                    let factor = rng.random::<f64>();
                    let (better, worse) = if fitness[a] > fitness[b] {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    for column in 0..d {
                        let (one, two) = match options.crossover {
                            GeneticCrossover::Heuristic => {
                                let best = starting[(better, column)];
                                (best, best + factor * (best - starting[(worse, column)]))
                            }
                            GeneticCrossover::Arithmetic => (
                                factor * starting[(a, column)]
                                    + (1.0 - factor) * starting[(b, column)],
                                factor * starting[(b, column)]
                                    + (1.0 - factor) * starting[(a, column)],
                            ),
                            GeneticCrossover::VariableExchange => {
                                if rng.random::<bool>() {
                                    (starting[(a, column)], starting[(b, column)])
                                } else {
                                    (starting[(b, column)], starting[(a, column)])
                                }
                            }
                        };
                        offspring[(2 * pair, column)] =
                            one.clamp(bounds.lower()[column], bounds.upper()[column]);
                        offspring[(2 * pair + 1, column)] =
                            two.clamp(bounds.lower()[column], bounds.upper()[column]);
                    }
                    crossed[2 * pair] = true;
                    crossed[2 * pair + 1] = true;
                }
            }
            let mut candidates = offspring.clone();
            let mut mutated = vec![false; n];
            let mut mutation_factors = Vec::with_capacity(n);
            let mut changed = crossed.clone();
            for row in 0..n {
                let draw = rng.random::<f64>();
                mutation_factors.push(draw);
                if draw < options.mutation_rate {
                    mutated[row] = true;
                    changed[row] = true;
                    match options.mutation {
                        GeneticMutation::UniformCoordinate => {
                            let column = rng.random_range(0..d);
                            let fraction = rng.random::<f64>();
                            candidates[(row, column)] = (bounds.lower()[column] * (1.0 - fraction)
                                + bounds.upper()[column] * fraction)
                                .clamp(bounds.lower()[column], bounds.upper()[column]);
                        }
                        GeneticMutation::Gaussian { relative_scale } => {
                            for column in 0..d {
                                if bounds.lower()[column] == bounds.upper()[column] {
                                    continue;
                                }
                                let step = standard_normal(rng) * relative_scale;
                                candidates[(row, column)] = (candidates[(row, column)]
                                    + step * (bounds.upper()[column] - bounds.lower()[column]))
                                    .clamp(bounds.lower()[column], bounds.upper()[column]);
                            }
                        }
                    }
                }
            }
            if candidates.iter().any(|x| !x.is_finite()) {
                status = Some(PopulationStop::NumericalError);
                break;
            }
            // Reuse generation-start observations. By default, new duplicate siblings remain
            // separate calls.
            let reused = matching_population_rows(&candidates, &starting, &changed);
            let mut evaluation_is_reused: Vec<_> = reused.iter().map(Option::is_some).collect();
            // With `reuse_equal_designs`, a changed row without a generation-start match takes a
            // stored observation of the run, or shares the call of an equal earlier sibling.
            let mut stored = vec![None; n];
            let mut sibling = vec![None; n];
            let mut first_row: HashMap<Vec<u64>, usize> = HashMap::new();
            let mut fresh = Vec::with_capacity(n);
            for row in (0..n).filter(|&row| changed[row] && reused[row].is_none()) {
                if let Some(observations) = observations.as_ref() {
                    let key = owned_design_key(candidates.row(row));
                    if let Some(value) = observations.get(&key) {
                        stored[row] = Some(*value);
                        evaluation_is_reused[row] = true;
                        continue;
                    }
                    if let Some(&first) = first_row.get(&key) {
                        sibling[row] = Some(first);
                        evaluation_is_reused[row] = true;
                        continue;
                    }
                    first_row.insert(key, row);
                }
                fresh.push(row);
            }
            if !run.fits(fresh.len()) {
                status = Some(PopulationStop::MaxEvaluations);
                break;
            }
            // The new candidates are independent, so they form one objective batch.
            let mut fresh_values = run
                .evaluate_rows(candidates.select(Axis(0), &fresh).view())?
                .into_iter();
            let mut accepted = vec![false; n];
            let mut row_values = vec![None; n];
            for row in 0..n {
                let value = if let Some(known) = reused[row] {
                    previous_values[known]
                } else if let Some(value) = stored[row] {
                    value
                } else if let Some(first) = sibling[row] {
                    // The first equal sibling has a lower row index, so its value is known.
                    row_values[first]
                } else if changed[row] {
                    fresh_values
                        .next()
                        .expect("one fresh value per changed new candidate")
                } else {
                    previous_values[row]
                };
                row_values[row] = value;
                ages[row] = ages[row].saturating_add(1);
                if better(value, state.objectives[row])
                    || ages[row] > options.maximum_population_age
                {
                    state.points.row_mut(row).assign(&candidates.row(row));
                    state.objectives[row] = value;
                    if changed[row] {
                        ages[row] = 1;
                    }
                    accepted[row] = true;
                }
            }
            if let Some(observations) = observations.as_mut() {
                for &row in &fresh {
                    observations
                        .entry(owned_design_key(candidates.row(row)))
                        .or_insert(row_values[row]);
                }
            }
            let details =
                options
                    .population
                    .history
                    .algorithm_details
                    .then(|| PopulationDetails::Genetic {
                        starting_population: starting,
                        fitness,
                        parent_indices: parents,
                        offspring,
                        candidates,
                        crossed,
                        crossover_factors,
                        mutated,
                        mutation_factors,
                        evaluation_is_reused,
                        accepted,
                        ages: ages.clone(),
                    });
            if run.record(iteration, &state, details, &mut progress) {
                status = Some(PopulationStop::Stopped);
                break;
            }
            if run.threshold_reached() {
                status = Some(PopulationStop::ObjectiveThreshold);
                break;
            }
            if default_population_converged(
                &state.objectives,
                previous_best,
                run.best.as_ref().map(|(_, value)| *value),
                &options.population,
            ) {
                status = Some(if state.objectives.len() == 1 {
                    PopulationStop::BestObjectiveChange
                } else {
                    PopulationStop::PopulationSpread
                });
                break;
            }
        }
    }
    if run.best.is_none() && !state.objectives.is_empty() {
        status = Some(PopulationStop::NoFiniteCandidate);
    }
    Ok(run.finish(initial_state, state, status.unwrap(), bounds))
}

/// Convert finite minimization values to stable normalized or rank weights. Invalid rows get zero.
fn genetic_fitness(values: &[Option<f64>], strategy: GeneticFitness) -> Vec<f64> {
    let finite: Vec<usize> = (0..values.len())
        .filter(|&i| values[i].is_some_and(f64::is_finite))
        .collect();
    let mut fitness = vec![0.0; values.len()];
    if finite.is_empty() {
        return fitness;
    }
    match strategy {
        GeneticFitness::Normalized { exponent } => {
            let low = finite
                .iter()
                .map(|&i| values[i].unwrap())
                .fold(f64::INFINITY, f64::min);
            let high = finite
                .iter()
                .map(|&i| values[i].unwrap())
                .fold(f64::NEG_INFINITY, f64::max);
            if high == low {
                for &i in &finite {
                    fitness[i] = 1.0;
                }
            } else {
                let scale = high.abs().max(low.abs());
                let span = high / scale - low / scale;
                for &i in &finite {
                    fitness[i] = ((high / scale - values[i].unwrap() / scale) / span)
                        .clamp(0.0, 1.0)
                        .powf(exponent);
                }
            }
        }
        GeneticFitness::Rank => {
            let mut ordered = finite;
            ordered.sort_by(|&a, &b| values[a].unwrap().total_cmp(&values[b].unwrap()));
            for (rank, &i) in ordered.iter().enumerate() {
                fitness[i] = (ordered.len() - rank) as f64;
            }
        }
    }
    fitness
}

/// Select one parent, excluding an optional prior parent and falling back to uniform zero-weight draws.
fn select_parent(
    fitness: &[f64],
    excluded: Option<usize>,
    strategy: GeneticSelection,
    rng: &mut (impl Rng + ?Sized),
) -> usize {
    match strategy {
        GeneticSelection::RouletteWheel => {
            let scale = fitness
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != excluded)
                .map(|(_, &x)| x)
                .fold(0.0, f64::max);
            if scale == 0.0 {
                return draw_index_excluding(fitness.len(), excluded, rng);
            }
            let total: f64 = fitness
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != excluded)
                .map(|(_, &x)| x / scale)
                .sum();
            let target = rng.random::<f64>() * total;
            let mut cumulative = 0.0;
            let mut last = 0;
            for (i, &weight) in fitness.iter().enumerate() {
                if Some(i) == excluded || weight == 0.0 {
                    continue;
                }
                last = i;
                cumulative += weight / scale;
                if target < cumulative {
                    return i;
                }
            }
            last
        }
        GeneticSelection::Tournament { size } => {
            let mut best = draw_index_excluding(fitness.len(), excluded, rng);
            for _ in 1..size {
                let next = draw_index_excluding(fitness.len(), excluded, rng);
                if fitness[next] > fitness[best] {
                    best = next;
                }
            }
            best
        }
    }
}

/// Draw a uniform index below count while excluding the optional single forbidden index.
fn draw_index_excluding(
    count: usize,
    excluded: Option<usize>,
    rng: &mut (impl Rng + ?Sized),
) -> usize {
    let mut index = rng.random_range(0..count - usize::from(excluded.is_some()));
    if excluded.is_some_and(|old| index >= old) {
        index += 1;
    }
    index
}

/// Draw one standard normal value with the Box-Muller transform from the supplied uniform RNG.
/// The transform maps two independent uniform values to a zero-mean, unit-variance normal value.
fn standard_normal(rng: &mut impl Rng) -> f64 {
    let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
    radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}

/// Repair Gaussian offspring at finite box faces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceBoundaryRepair {
    /// Reflect repeatedly through both faces. This preserves the Python CMA-ES default.
    Mirrored,
    /// Clip coordinates to their nearest face. This can accumulate offspring on a boundary.
    Clipped,
}

/// Covariance matrix adaptation evolution strategy (CMA-ES) controls.
#[derive(Debug, Clone)]
pub struct CovarianceMatrixAdaptationOptions {
    /// Optional clone-shared total callback-row ledger. None starts an unlimited per-run ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Maximum complete offspring generations. The default is 300.
    pub max_iterations: usize,
    /// Hard total objective and constraint callback-row budget, including the initial mean. Default 100000.
    pub max_evaluations: usize,
    /// Offspring count, at least four. None uses 4 + floor(3*ln(free_dimension)).
    pub population_size: Option<usize>,
    /// Finite positive initial standard-deviation multiplier in normalized coordinates.
    pub initial_step_size: f64,
    /// Finite nonnegative limit on sigma times the largest covariance standard deviation.
    pub point_tolerance: f64,
    /// Finite nonnegative absolute offspring objective-range limit. Both tests must pass.
    pub objective_tolerance: f64,
    /// Gaussian offspring boundary repair.
    pub boundary_repair: CovarianceBoundaryRepair,
    /// Policy for nonfinite callback observations.
    pub invalid_objective: InvalidObjectivePolicy,
    /// Retain the evaluated initial mean and final offspring rows.
    pub retain_populations: bool,
    /// Optional generation, distribution, and population diagnostics.
    pub history: PopulationHistoryOptions,
}

impl Default for CovarianceMatrixAdaptationOptions {
    fn default() -> Self {
        Self {
            evaluation_ledger: None,
            max_iterations: 300,
            max_evaluations: 100_000,
            population_size: None,
            initial_step_size: 0.2,
            point_tolerance: 1e-7,
            objective_tolerance: 1e-10,
            boundary_repair: CovarianceBoundaryRepair::Mirrored,
            invalid_objective: InvalidObjectivePolicy::Error,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl CovarianceMatrixAdaptationOptions {
    /// Reject controls that do not need a box: a nonpositive or nonfinite `initial_step_size`, a
    /// negative or nonfinite `point_tolerance` or `objective_tolerance`, the history settings, and
    /// a `population_size` below four. Return an input error before any model work. The solver
    /// also checks the box widths and the initial mean against the box.
    pub fn validate(&self) -> Result<()> {
        positive(self.initial_step_size, "initial_step_size")?;
        nonnegative(self.point_tolerance, "point_tolerance")?;
        nonnegative(self.objective_tolerance, "objective_tolerance")?;
        validate_history(&self.history)?;
        if self.population_size.is_some_and(|n| n < 4) {
            return input_error("CMA-ES population_size must be at least four");
        }
        Ok(())
    }
}

/// Minimize a scalar with positive-weight full-covariance CMA-ES over a finite-width box.
///
/// Inputs are a mutable objective, box, one feasible initial mean, mutable RNG, options, and optional
/// progress callback. Return the best finite evaluated design, actual work, stop reason, and optional
/// distribution history. Normalize free coordinates to `[0, 1]` and exclude fixed coordinates.
/// Sample Gaussian offspring, repair them at the bounds, and recombine the best half with positive
/// logarithmic weights. Whiten mean steps to update the cumulative step-size path. A second path
/// and selected repaired steps update the full covariance. Floor eigenvalues relative to the largest.
/// The floored eigenpairs of this update give the sampling root and the whitening of the next
/// generation, so each generation decomposes one matrix. The first generation uses the identity.
/// Require both small normalized sampling scale and small finite objective spread for convergence.
/// These tests describe a contracted sampling distribution. They do not establish stationarity.
/// Mirroring changes Gaussian invariance near bounds. This variant has no active negative weights,
/// automatic restarts, or elitist parent selection. Each complete generation must fit the call budget.
/// Under Reject, invalid offspring rank last; fewer than half finite offspring stops without updating.
/// A `ChaCha8Rng` generator is copied into `initial_rng_state` before the first draw.
pub fn covariance_matrix_adaptation(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    initial_mean: ArrayView1<'_, f64>,
    rng: &mut (impl Rng + 'static),
    options: &CovarianceMatrixAdaptationOptions,
    mut progress: Option<&mut PopulationProgressCallback<'_>>,
) -> Result<PopulationResult> {
    validate_widths(bounds)?;
    crate::evaluation::validate_point(initial_mean, &crate::PointBounds::from(bounds))?;
    positive(options.initial_step_size, "initial_step_size")?;
    nonnegative(options.point_tolerance, "point_tolerance")?;
    nonnegative(options.objective_tolerance, "objective_tolerance")?;
    validate_history(&options.history)?;
    if options.population_size.is_some_and(|n| n < 4) {
        return input_error("CMA-ES population_size must be at least four");
    }
    let widths = bounds.lengths();
    let free: Vec<usize> = (0..bounds.dimension())
        .filter(|&i| widths[i] > 0.0)
        .collect();
    let d = free.len();
    let n = options
        .population_size
        .unwrap_or_else(|| 4 + (3.0 * (d.max(1) as f64).ln()).floor() as usize);
    validate_matrix_size(n, bounds.dimension())?;
    validate_matrix_size(d, d)?;
    let shared = PopulationOptions {
        population_size: n,
        max_iterations: options.max_iterations,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        population_tolerance: None,
        convergence_tolerance: None,
        invalid_objective: options.invalid_objective,
        retain_populations: options.retain_populations,
        history: options.history.clone(),
        ..PopulationOptions::default()
    };
    let mut run = ScalarRun::new(objective, &shared);
    run.initial_rng_state = copy_rng_state(&*rng);
    let mut state = ScalarPopulation {
        points: Array2::zeros((0, bounds.dimension())),
        objectives: Vec::new(),
    };
    run.initial_plan = Some(initial_mean.insert_axis(Axis(0)).to_owned());
    if run.fits(1) {
        let value = run.evaluate(initial_mean)?;
        state.points = initial_mean.insert_axis(ndarray::Axis(0)).to_owned();
        state.objectives.push(value);
    }
    let initial_state = state.clone();
    if state.points.nrows() == 0 {
        return Ok(run.finish(initial_state, state, PopulationStop::MaxEvaluations, bounds));
    }
    if d == 0 {
        let status = if run.best.is_some() {
            PopulationStop::FixedBounds
        } else {
            PopulationStop::NoValidObjective
        };
        return Ok(run.finish(initial_state, state, status, bounds));
    }
    let dimension = d as f64;
    let mu = n / 2;
    let mut weights: Vec<f64> = (1..=mu)
        .map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln())
        .collect();
    let total: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    let effective = 1.0 / weights.iter().map(|x| x * x).sum::<f64>();
    let cc = (4.0 + effective / dimension) / (dimension + 4.0 + 2.0 * effective / dimension);
    let cs = (effective + 2.0) / (dimension + effective + 5.0);
    let c1 = 2.0 / ((dimension + 1.3).powi(2) + effective);
    let cmu = (1.0 - c1)
        .min(2.0 * (effective - 2.0 + 1.0 / effective) / ((dimension + 2.0).powi(2) + effective));
    let damping = 1.0 + cs + 2.0 * (((effective - 1.0) / (dimension + 1.0)).sqrt() - 1.0).max(0.0);
    let expected_norm =
        dimension.sqrt() * (1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension.powi(2)));
    let mut mean = DVector::from_iterator(
        d,
        free.iter()
            .map(|&i| (initial_mean[i] - bounds.lower()[i]) / widths[i]),
    );
    let mut covariance = DMatrix::<f64>::identity(d, d);
    // Eigenpairs of the covariance, C = V diag(lambda) V^T. The update step produces them, so
    // the next generation samples from them without a second decomposition.
    let mut eigenvalues = DVector::<f64>::from_element(d, 1.0);
    let mut eigenvectors = DMatrix::<f64>::identity(d, d);
    let mut pc = DVector::<f64>::zeros(d);
    let mut ps = DVector::<f64>::zeros(d);
    let mut sigma = options.initial_step_size;
    let mut status = PopulationStop::MaxIterations;
    for iteration in 1..=options.max_iterations {
        if !run.fits(n) {
            status = PopulationStop::MaxEvaluations;
            break;
        }
        // Sampling root C^(1/2) = V diag(sqrt(lambda)) V^T.
        let root =
            scaled_columns(&eigenvectors, &eigenvalues.map(f64::sqrt)) * eigenvectors.transpose();
        let starting_mean = physical_mean(&mean, &free, initial_mean, bounds);
        let starting_covariance = covariance.clone();
        let starting_sigma = sigma;
        let mut normalized = Vec::with_capacity(n);
        let mut points = Array2::zeros((n, bounds.dimension()));
        let mut sampling_finite = true;
        for row in 0..n {
            let z = DVector::from_fn(d, |_, _| standard_normal(rng));
            let mut sampled = &mean + sigma * (&root * z);
            if sampled.iter().any(|x| !x.is_finite()) {
                sampling_finite = false;
                break;
            }
            for value in sampled.iter_mut() {
                *value = match options.boundary_repair {
                    CovarianceBoundaryRepair::Mirrored => 1.0 - (value.rem_euclid(2.0) - 1.0).abs(),
                    CovarianceBoundaryRepair::Clipped => value.clamp(0.0, 1.0),
                };
            }
            let physical = physical_mean(&sampled, &free, initial_mean, bounds);
            points.row_mut(row).assign(&physical);
            normalized.push(sampled);
        }
        if !sampling_finite {
            status = PopulationStop::NumericalError;
            break;
        }
        // The sampled offspring are independent, so they form one objective batch.
        let values = run.evaluate_rows(points.view())?;
        state = ScalarPopulation {
            points,
            objectives: values,
        };
        let mut order: Vec<usize> = (0..n)
            .filter(|&i| state.objectives[i].is_some_and(f64::is_finite))
            .collect();
        order.sort_by(|&a, &b| {
            state.objectives[a]
                .unwrap()
                .total_cmp(&state.objectives[b].unwrap())
        });
        if order.len() < mu {
            run.record(iteration, &state, None, &mut progress);
            status = PopulationStop::InsufficientValidOffspring;
            break;
        }
        let selected = order[..mu].to_vec();
        let steps: Vec<DVector<f64>> = selected
            .iter()
            .map(|&i| (&normalized[i] - &mean) / sigma)
            .collect();
        let mut mean_step = DVector::zeros(d);
        let mut next_mean = DVector::zeros(d);
        for (parent, &index) in selected.iter().enumerate() {
            mean_step += weights[parent] * &steps[parent];
            next_mean += weights[parent] * &normalized[index];
        }
        let whitened = inverse_root_product(&eigenvalues, &eigenvectors, &mean_step);
        ps = (1.0 - cs) * ps + (cs * (2.0 - cs) * effective).sqrt() * whitened;
        let step_path_norm = ps.iter().fold(0.0f64, |norm, x| norm.hypot(*x));
        if !step_path_norm.is_finite() {
            run.record(iteration, &state, None, &mut progress);
            status = PopulationStop::NumericalError;
            break;
        }
        let correction = (1.0 - (1.0 - cs).powf(2.0 * iteration as f64)).sqrt();
        let use_path = step_path_norm / correction / expected_norm < 1.4 + 2.0 / (dimension + 1.0);
        pc *= 1.0 - cc;
        if use_path {
            pc += (cc * (2.0 - cc) * effective).sqrt() * &mean_step;
        }
        let mut rank_mu = DMatrix::<f64>::zeros(d, d);
        for (weight, step) in weights.iter().zip(&steps) {
            rank_mu += *weight * step * step.transpose();
        }
        let old_weight = 1.0 - c1 - cmu + if use_path { 0.0 } else { c1 * cc * (2.0 - cc) };
        let proposed = old_weight * &covariance + c1 * &pc * pc.transpose() + cmu * rank_mu;
        let Some((mut next_values, next_vectors)) = symmetric_eigensystem(&proposed) else {
            run.record(iteration, &state, None, &mut progress);
            status = PopulationStop::NumericalError;
            break;
        };
        let maximum = next_values.iter().copied().fold(0.0, f64::max).max(1e-300);
        for value in next_values.iter_mut() {
            *value = value.max(maximum * 1e-14);
        }
        covariance = scaled_columns(&next_vectors, &next_values) * next_vectors.transpose();
        eigenvalues = next_values;
        eigenvectors = next_vectors;
        let exponent = cs / damping * (step_path_norm / expected_norm - 1.0);
        sigma *= exponent.clamp(-50.0, 50.0).exp();
        mean = next_mean;
        // Arithmetic that lost the distribution state has no valid record or convergence evidence.
        if !sigma.is_finite()
            || covariance
                .iter()
                .chain(pc.iter())
                .chain(ps.iter())
                .any(|x| !x.is_finite())
        {
            run.record(iteration, &state, None, &mut progress);
            status = PopulationStop::NumericalError;
            break;
        }
        let details = shared.history.algorithm_details.then(|| {
            PopulationDetails::CovarianceMatrixAdaptation {
                free_indices: free.clone(),
                starting_mean,
                mean: physical_mean(&mean, &free, initial_mean, bounds),
                starting_covariance: matrix_to_array(&starting_covariance),
                covariance: matrix_to_array(&covariance),
                starting_step_size: starting_sigma,
                step_size: sigma,
                covariance_path: Array1::from_iter(pc.iter().copied()),
                step_size_path: Array1::from_iter(ps.iter().copied()),
                selected_indices: selected,
                recombination_weights: weights.clone(),
            }
        });
        if run.record(iteration, &state, details, &mut progress) {
            status = PopulationStop::Stopped;
            break;
        }
        // Test convergence first. A contracted distribution with flat values meets the stated test,
        // even when its step size has left the numerical range.
        let sampling_scale = sigma * eigenvalues.iter().copied().fold(0.0, f64::max).sqrt();
        if sampling_scale <= options.point_tolerance
            && scalar_spread(&state.objectives, Some(options.objective_tolerance))
        {
            status = PopulationStop::SamplingSpread;
            break;
        }
        if !sampling_scale.is_finite() || sigma <= f64::MIN_POSITIVE {
            status = PopulationStop::NumericalError;
            break;
        }
    }
    Ok(run.finish(initial_state, state, status, bounds))
}

/// Return `matrix * diag(scales)`: column `j` of `matrix` times `scales[j]`.
/// This is the product with a diagonal matrix, without the dense `d x d` product.
fn scaled_columns(matrix: &DMatrix<f64>, scales: &DVector<f64>) -> DMatrix<f64> {
    let mut scaled = matrix.clone();
    for (mut column, scale) in scaled.column_iter_mut().zip(scales.iter()) {
        column *= *scale;
    }
    scaled
}

/// Return `C^(-1/2) * vector` for the covariance `C = V diag(lambda) V^T`.
///
/// Inputs: positive finite eigenvalues `lambda`, orthonormal eigenvectors `V` in the columns, and
/// a vector of the same dimension. Output: `V * ((V^T * vector) / sqrt(lambda))`. Two
/// matrix-vector products cost O(d^2), where the explicit inverse root would cost O(d^3).
/// CMA-ES uses this whitened mean step for its step-size path.
fn inverse_root_product(
    eigenvalues: &DVector<f64>,
    eigenvectors: &DMatrix<f64>,
    vector: &DVector<f64>,
) -> DVector<f64> {
    let mut coordinates = eigenvectors.tr_mul(vector);
    for (value, eigenvalue) in coordinates.iter_mut().zip(eigenvalues.iter()) {
        *value *= 1.0 / eigenvalue.sqrt();
    }
    eigenvectors * coordinates
}

/// Decompose a finite symmetric covariance with a bounded eigensolver iteration count.
/// Return eigenpairs or None when arithmetic/decomposition fails. Initial covariance must be positive definite.
fn symmetric_eigensystem(matrix: &DMatrix<f64>) -> Option<(DVector<f64>, DMatrix<f64>)> {
    if matrix.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let symmetric = 0.5 * matrix + 0.5 * matrix.transpose();
    let iterations = matrix
        .nrows()
        .saturating_mul(matrix.nrows())
        .saturating_mul(100)
        .max(100);
    let decomposition = SymmetricEigen::try_new(symmetric, 1e-14, iterations)?;
    if decomposition
        .eigenvalues
        .iter()
        .chain(decomposition.eigenvectors.iter())
        .any(|x| !x.is_finite())
    {
        return None;
    }
    Some((decomposition.eigenvalues, decomposition.eigenvectors))
}

/// Map normalized free coordinates to one finite physical design and preserve fixed coordinates.
fn physical_mean(
    mean: &DVector<f64>,
    free: &[usize],
    template: ArrayView1<'_, f64>,
    bounds: &DesignBox,
) -> Array1<f64> {
    let mut result = template.to_owned();
    for (j, &i) in free.iter().enumerate() {
        result[i] = (bounds.lower()[i] * (1.0 - mean[j]) + bounds.upper()[i] * mean[j])
            .clamp(bounds.lower()[i], bounds.upper()[i]);
    }
    result
}

/// Copy a column-major linear-algebra matrix into a sample-major ndarray without transposition.
fn matrix_to_array(matrix: &DMatrix<f64>) -> Array2<f64> {
    Array2::from_shape_fn((matrix.nrows(), matrix.ncols()), |(i, j)| matrix[(i, j)])
}

/// Direct sample comparison controls. No population-update model is used.
#[derive(Debug, Clone)]
pub struct BruteForceOptions {
    /// Optional clone-shared total callback-row ledger. None starts an unlimited per-run ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Hard total callback-row budget for generated and explicit designs. Explicit samples never override it.
    pub max_evaluations: usize,
    /// Maximum rows per stopping batch. None uses ceil(sqrt(sample_count)), with or without a threshold.
    pub batch_size: Option<usize>,
    /// Optional non-NaN threshold. Negative infinity disables success; positive infinity accepts any finite feasible scalar.
    pub objective_threshold: Option<f64>,
    /// Rows evaluated before generated rows, inside the same budget. Explicit points replace them.
    /// A supplied design is known evidence, and it costs one row of the budget.
    /// The rows must be finite, inside the box, and no more than `max_evaluations`.
    pub initial_designs: Option<Array2<f64>>,
    /// Sampler for generated rows after any supplied initial designs.
    pub sampling: PopulationSampling,
    /// Generate the rows of each batch just before the batch is evaluated. Default: false.
    ///
    /// Behavior: false generates every planned row before the first batch, in one sampler call.
    /// True applies to generated rows only, so explicit `points` are an input error. Each batch
    /// then first takes the remaining `initial_designs` rows, and one sampler call supplies the
    /// missing rows of the batch; a batch that the initial designs fill makes no sampler call.
    /// The batch size, the threshold test, the stop request, the incumbent, the counts, and the
    /// status rules do not change. A batch that the budget denies is not generated. Exception:
    /// under `PopulationFeasibilityOptions::reuse_equal_designs` the domain route reserves only the
    /// batch rows without a stored observation, so it generates the batch before the reservation.
    /// `planned_initial_population` then holds the supplied initial rows and every generated row,
    /// in order (also a generated batch that the reservation then denied), and no row of a batch
    /// that was never generated.
    ///
    /// Theory: the default uniform sampler draws one value per free coordinate in row order, so
    /// lazy batches give exactly the rows of one eager call. A Latin hypercube or a custom sampler
    /// builds one design per call, so a call per batch can give another row set.
    /// Tradeoff: a threshold or callback stop leaves later rows ungenerated (less memory and no
    /// sampler work for them), so the caller-owned generator stops earlier.
    /// DesignOptPy has the same option (`SamplingOptions.lazy_sampling`). DesignOptPy generates a
    /// denied batch before it learns of the denial, so after a denied run the generator states
    /// differ, and a run whose first batch is denied returns the first supplied initial row here,
    /// or no point without one, where DesignOptPy returns the first row of the generated batch.
    pub lazy_sampling: bool,
    /// Policy for nonfinite observations.
    pub invalid_objective: InvalidObjectivePolicy,
    /// Retain all evaluated points and observations in final_population.
    pub retain_populations: bool,
    /// Batch-incumbent history controls. Algorithm details are absent for this direct method.
    pub history: PopulationHistoryOptions,
}

impl Default for BruteForceOptions {
    fn default() -> Self {
        Self {
            evaluation_ledger: None,
            max_evaluations: 1000,
            batch_size: None,
            objective_threshold: None,
            initial_designs: None,
            sampling: PopulationSampling::Uniform,
            lazy_sampling: false,
            invalid_objective: InvalidObjectivePolicy::Error,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
        }
    }
}

/// Input error of `BruteForceOptions::lazy_sampling` with explicit points, which supply every row.
pub(crate) const LAZY_SAMPLING_WITH_POINTS: &str =
    "lazy_sampling applies to generated rows; explicit points supply every row";

impl BruteForceOptions {
    /// Reject controls that do not need a box: the history settings, `batch_size == Some(0)`,
    /// and a NaN `objective_threshold`. Return an input error before any model work. The solver
    /// also checks the box widths and the explicit and initial rows against the box, and rejects
    /// `lazy_sampling` with explicit points, which this method cannot see.
    pub fn validate(&self) -> Result<()> {
        validate_history(&self.history)?;
        if self.batch_size == Some(0) {
            return input_error("batch_size must be positive when supplied");
        }
        if self.objective_threshold.is_some_and(f64::is_nan) {
            return input_error("objective_threshold must not be NaN");
        }
        Ok(())
    }
}

/// Minimize by direct comparison of explicit or generated finite box samples.
///
/// `points = Some(rows)` evaluates only those feasible rows, in their supplied order, up to the
/// hard budget. `points = None` evaluates `options.initial_designs` first, then generates the rest of
/// max_evaluations rows using the supplied RNG. Return the best finite observation, counts, stop reason,
/// and optional evaluated sample/batch records. A zero budget performs no evaluations and has no incumbent.
/// A batch record holds the best finite observation so far and, with `history.populations`, only
/// the rows of its own batch. The records together therefore hold every evaluated sample once.
/// Check the finite objective threshold only after a complete batch. Without an explicit batch
/// size, use ceil(sqrt(sample_count)) rows, independently of the threshold.
/// Finishing explicit samples or exhausting a call budget is unsuccessful completion. A threshold
/// hit is success but does not prove stationarity or global optimality. Explicit samples remain capped.
/// This entry point requires box-feasible samples; the domain entry point exposes raw sweep semantics.
/// In generated mode, a `ChaCha8Rng` generator is copied into `initial_rng_state` before the first
/// draw. Explicit points draw nothing, so they record no generator state.
/// By default, one sampler call generates every planned row before the first batch. With
/// `options.lazy_sampling`, each admitted batch takes the remaining initial designs, and one
/// sampler call generates its missing rows after the budget admitted the batch; a denied batch
/// draws nothing (see `BruteForceOptions::lazy_sampling`).
/// Errors: `InvalidInput` for invalid options, rows, or widths, and for `lazy_sampling` with
/// explicit points (`"lazy_sampling applies to generated rows; explicit points supply every row"`),
/// before any draw or callback. Callback errors propagate.
pub fn brute_force_sampling(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    points: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &BruteForceOptions,
    mut progress: Option<&mut PopulationProgressCallback<'_>>,
) -> Result<PopulationResult> {
    validate_widths(bounds)?;
    validate_history(&options.history)?;
    if options.batch_size == Some(0) {
        return input_error("batch_size must be positive when supplied");
    }
    if options.objective_threshold.is_some_and(f64::is_nan) {
        return input_error("objective_threshold must not be NaN");
    }
    validate_initial(bounds, points, usize::MAX)?;
    let supplied = options.initial_designs.as_ref().map(|x| x.view());
    if points.is_none() {
        validate_initial(bounds, supplied, options.max_evaluations)?;
    }
    if points.is_some() && options.lazy_sampling {
        return input_error(LAZY_SAMPLING_WITH_POINTS);
    }
    let planned = points.map_or(options.max_evaluations, |x| x.nrows());
    let count = planned.min(options.max_evaluations);
    let rng_state = points.is_none().then(|| copy_rng_state(&*rng)).flatten();
    let lazy = options.lazy_sampling;
    let mut candidates = if let Some(points) = points {
        points.slice_axis(Axis(0), Slice::from(..count)).to_owned()
    } else if lazy {
        // Only the supplied initial rows exist before the first batch.
        supplied.map_or_else(
            || Array2::zeros((0, bounds.dimension())),
            |rows| rows.to_owned(),
        )
    } else {
        initial_designs(bounds, supplied, count, options.sampling, rng)?
    };
    let batch = options
        .batch_size
        .unwrap_or_else(|| (count as f64).sqrt().ceil() as usize)
        .max(1);
    let shared = PopulationOptions {
        population_size: count.max(1),
        max_iterations: usize::MAX,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        population_tolerance: None,
        convergence_tolerance: None,
        invalid_objective: options.invalid_objective,
        sampling: options.sampling,
        retain_populations: options.retain_populations,
        history: options.history.clone(),
        // Sampling tests its own BruteForceOptions::objective_threshold.
        objective_threshold: None,
    };
    let mut run = ScalarRun::new(objective, &shared);
    run.initial_rng_state = rng_state;
    if !lazy {
        run.initial_plan = Some(candidates.clone());
    }
    let mut values = Vec::with_capacity(count);
    let mut processed = 0;
    let mut iteration = 0;
    let mut status = if points.is_some() && planned < options.max_evaluations {
        PopulationStop::SamplesExhausted
    } else {
        PopulationStop::MaxEvaluations
    };
    while processed < count {
        let end = processed.saturating_add(batch).min(count);
        if !run.fits(end - processed) {
            status = PopulationStop::MaxEvaluations;
            break;
        }
        if lazy && end > candidates.nrows() {
            // The remaining initial designs come first; one sampler call fills the rest.
            let missing = end - candidates.nrows();
            let generated = initial_designs(bounds, None, missing, options.sampling, rng)?;
            candidates
                .append(Axis(0), generated.view())
                .expect("generated rows have the box dimension");
        }
        // The samples of one batch are independent, so they form one objective batch.
        values.extend(
            run.evaluate_rows(candidates.slice_axis(Axis(0), Slice::from(processed..end)))?,
        );
        let first = processed;
        processed = end;
        iteration += 1;
        // A batch record holds only the rows of its own batch, so the records together hold every
        // evaluated sample exactly once. Copy them only when a record keeps them.
        let observed = || ScalarPopulation {
            points: candidates
                .slice_axis(Axis(0), Slice::from(first..processed))
                .to_owned(),
            objectives: values[first..processed].to_vec(),
        };
        if run.record_with(iteration, observed, None, &mut progress) {
            status = PopulationStop::Stopped;
            break;
        }
        if options
            .objective_threshold
            .is_some_and(|target| run.best.as_ref().is_some_and(|(_, value)| *value <= target))
        {
            status = PopulationStop::ObjectiveThreshold;
            break;
        }
    }
    let final_state = ScalarPopulation {
        points: candidates
            .slice_axis(Axis(0), Slice::from(..processed))
            .to_owned(),
        objectives: values,
    };
    if lazy {
        // The plan holds the supplied initial rows and every generated row, in order.
        run.initial_plan = Some(candidates);
    }
    let initial = if processed > 0 {
        ScalarPopulation {
            points: final_state
                .points
                .slice_axis(Axis(0), Slice::from(..1))
                .to_owned(),
            objectives: final_state.objectives[..1].to_vec(),
        }
    } else {
        final_state.clone()
    };
    Ok(run.finish(initial, final_state, status, bounds))
}

/// Bind a scalar objective, finite box, optional physical constraints, and integer-coordinate indices.
///
/// The additive domain solvers validate this record before callback work. Initial and trial designs
/// are projected onto declared integer coordinates before either callback. Constraint signs and
/// tolerances use the existing constrained component: inequalities c <= tolerance and equalities
/// abs(h) <= tolerance. No penalty transformation replaces the original objective or residuals.
pub struct PopulationProblem<'model, 'constraint> {
    /// Mutable finite-scalar objective. Callback errors propagate unchanged.
    pub objective: &'model mut dyn Objective,
    /// Original finite inclusive box. Moving methods also require finite coordinate widths.
    pub bounds: &'model DesignBox,
    /// Optional original residual callback and its per-residual physical tolerances.
    pub constraints: Option<&'model mut NonlinearConstraints<'constraint>>,
    /// Distinct zero-based integer-coordinate indices. Empty means a continuous design domain.
    pub integer_variables: Vec<usize>,
}

impl<'model, 'constraint> PopulationProblem<'model, 'constraint> {
    /// Bind an objective and box with no constraints or integer coordinates.
    /// Set the public constraints and integer_variables fields before a domain solver call.
    pub fn new(objective: &'model mut dyn Objective, bounds: &'model DesignBox) -> Self {
        Self {
            objective,
            bounds,
            constraints: None,
            integer_variables: Vec::new(),
        }
    }
}

/// Choose how a bounded real proposal becomes an admissible integer coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegerProjection {
    /// Round to nearest, with exact half ties choosing the even integer. This matches NumPy rint.
    TiesToEven,
    /// Round to nearest, with exact half ties choosing the integer farther from zero.
    TiesAwayFromZero,
}

/// Decide whether a passed convergence test can stop a population with a physically infeasible
/// member under `ConstraintSelection::FeasibleFirst`.
///
/// The policy applies to every convergence test of every domain population method: the default
/// spread and singleton tests, the CMA-ES sampling-spread test, and a custom convergence callback.
/// `ConstraintSelection::ScalarMerit` does not read it, because that mode has no feasibility gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfeasibleSpreadPolicy {
    /// A passed test stops the run only while every current design satisfies its physical
    /// constraints; otherwise the search continues. This is the default.
    ContinueSearch,
    /// A passed test also stops a population with a physically infeasible member. The result keeps
    /// separate feasibility evidence, and such a stop is unsuccessful.
    StopWithEvidence,
}

/// Choose how constraints enter the comparison of two designs in the domain population methods.
///
/// Behavior: `FeasibleFirst` ranks two designs by the pair (largest tolerance-adjusted excess,
/// original objective) in lexicographic order, which is known as Deb's rules. `ScalarMerit` ranks
/// them by the merit only (`FeasiblePopulationCandidate::merit`), and no convergence test waits
/// for a physically feasible population. The constraints qualify the returned design in both modes.
/// Differential evolution, particle swarm, the genetic algorithm, and CMA-ES support both modes.
/// Direct sampling and Pareto search rank feasible first only, so they reject `ScalarMerit`.
/// A problem without constraints gives the same run in both modes.
///
/// Theory: feasible-first ranking needs no weight that converts constraint units into objective
/// units, and it returns the best feasible design when one was observed. Scalar-merit ranking is
/// the comparison in which merit terms (penalties, barriers, multipliers, weights) take effect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConstraintSelection {
    /// Rank by the largest tolerance-adjusted excess, then by the original objective (Deb's rules).
    /// This is the default.
    #[default]
    FeasibleFirst,
    /// Rank by the merit only. The constraints still qualify the returned design.
    ScalarMerit,
}

impl ConstraintSelection {
    /// Return the exact interface name: `feasible-first` or `scalar-merit`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FeasibleFirst => "feasible-first",
            Self::ScalarMerit => "scalar-merit",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return None for an unsupported name.
    /// Accept `feasible-first` and `scalar-merit`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["feasible-first", "scalar-merit"]) {
            Some("feasible-first") => Some(Self::FeasibleFirst),
            Some("scalar-merit") => Some(Self::ScalarMerit),
            _ => None,
        }
    }
}

/// Decide whether the objective runs at a design whose constraint residuals violate their tolerances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfeasibleObjectiveEvaluation {
    /// Evaluate the objective first and the constraints second at every design. This is the default.
    Evaluate,
    /// Evaluate the constraints first, and skip the objective when a residual violates its tolerance.
    ///
    /// The skipped objective has no value and sets `objective_skipped` on the candidate. Selection
    /// compares two physically infeasible designs by violation first, so it reads their objective
    /// only on an exact violation tie. Tradeoff: objective counts fall by the infeasible share of
    /// the designs, and a budget-limited run continues further. The objective tie-break between
    /// infeasible designs, `best_objective`, and the objective spread of a population with an
    /// infeasible member are lost. A nonfinite objective at an infeasible design raises no error.
    /// Differential evolution, particle swarm, direct sampling, and Pareto search support it.
    /// The genetic algorithm and CMA-ES select among finite objectives, so they reject it.
    Skip,
}

/// Explicit domain policies shared by constrained/integer differential evolution and direct sampling.
#[derive(Clone, Debug)]
pub struct PopulationFeasibilityOptions {
    /// Additional hard residual-callback cap. The solver's total objective-plus-constraint cap also applies.
    /// `None` is unlimited, as in DesignOptPy. The cap is ignored when no residual callback is declared.
    pub max_constraint_evaluations: Option<usize>,
    /// Round integer proposals, then clip them to ceil(lower) through floor(upper).
    pub integer_projection: IntegerProjection,
    /// Whether a passed convergence test can stop a population with a physically infeasible member
    /// under `ConstraintSelection::FeasibleFirst`: the default spread and singleton tests, the CMA-ES
    /// sampling-spread test, and a custom convergence callback, in every domain population method.
    /// `ConstraintSelection::ScalarMerit` does not read it. Default: `ContinueSearch`.
    pub infeasible_spread: InfeasibleSpreadPolicy,
    /// How constraints enter the comparison of two designs. Default: `FeasibleFirst`.
    ///
    /// `FeasibleFirst` ranks two designs by the pair (largest tolerance-adjusted excess, original
    /// objective), and a convergence test stops only a physically feasible population (see
    /// `infeasible_spread`). `ScalarMerit` ranks by `FeasiblePopulationCandidate::merit` only, the
    /// merit of the policy `evaluation`; every incumbent, the spread tests, and the genetic fitness
    /// read the merit, and no feasibility gate applies. The constraints still qualify the returned
    /// design (`feasible`, public status).
    /// Feasible-first needs no weight that mixes objective and constraint units.
    /// Tradeoff of the default: a run can use more evaluations, because agreement among infeasible
    /// designs cannot stop it. Direct sampling and Pareto search reject `ScalarMerit`, and
    /// `ScalarMerit` requires `infeasible_objective = Evaluate`, because it reads every objective.
    /// `FeasibleFirst` rejects a merit term of `evaluation`, because its ranking would not read it.
    pub constraint_selection: ConstraintSelection,
    /// Merit policy of the scalar-merit ranking. Default: `EvaluationOptions::default()`, no term.
    ///
    /// Behavior: with the original objective `f`, the inequality residuals `c` (feasible when
    /// `c <= 0`), and the equality residuals `h` of a design, its merit is
    ///
    /// ```text
    /// merit = f + sum(lambda_i * c) + sum(w_i * max(c, 0)) + sum(lambda_e * h) + sum(w_e * |h|)
    ///           + [r > 0] * (r * sum(B(c)) + (sum(P_i(c)) + sum(P_e(h))) / r)
    /// ```
    ///
    /// with the multipliers `lambda`, the merit weights `w`, the penalty constant `r`, the
    /// penalties `P`, and the barrier `B` of this policy (see the `merit` module). Under
    /// `ScalarMerit`, differential evolution, particle swarm, the genetic algorithm, and CMA-ES
    /// rank this merit (`FeasiblePopulationCandidate::merit`). `objective_value` stays the
    /// original objective.
    /// A `+inf` objective or a rejecting residual gives the merit `+inf` without a policy call.
    ///
    /// Theory: the terms move the scalar-merit ranking toward the feasible region with weights in
    /// objective units; they do not decide feasibility, which the residual tolerances decide.
    ///
    /// Input errors before any draw or callback (`InvalidInput`): an invalid policy
    /// (`EvaluationOptions::validate`); a scalarizer, because the domain objective is already
    /// scalar; any term under `FeasibleFirst`, also without constraints, as in DesignOptPy; and any
    /// term or a scalarizer in direct sampling and Pareto search, which rank feasible first only.
    /// A term is a penalty or barrier callback, or a nonzero penalty constant, multiplier, or merit
    /// weight. DesignOptPy has the same field (`PopulationOptions.evaluation`).
    pub evaluation: EvaluationOptions,
    /// Whether the objective runs at a design that violates its constraints. Default: `Evaluate`.
    pub infeasible_objective: InfeasibleObjectiveEvaluation,
    /// Reuse the observation of an equal projected design instead of calling the models again.
    /// Default: false.
    ///
    /// The solver keeps every evaluated candidate in a map keyed by the exact coordinates of its
    /// projected design. A later equal design reuses the stored candidate (with its `evaluation`
    /// record), without a callback or a reserved budget row, and the result counts it in
    /// `reused_evaluations`. On integer and coarse mixed domains, a contracting population
    /// projects many trials onto evaluated lattice points.
    /// Initialization, differential evolution, the genetic algorithm, and direct sampling reserve
    /// only the designs that need a call. Particle swarm, CMA-ES, and Pareto search reserve their
    /// complete batch before they draw it, and release the unused rows.
    /// Tradeoff: callback counts fall and a budget-limited run continues further, so its result can
    /// differ. The reuse assumes deterministic models: a noisy or stateful callback gets fewer fresh
    /// observations. The map grows with the number of distinct evaluated designs.
    pub reuse_equal_designs: bool,
    /// Whether the records keep the objective decomposition (`ObjectiveEvaluation`) of the
    /// evaluated designs. Default: false.
    ///
    /// True runs the penalty and barrier policies of `evaluation` for every evaluated row, also
    /// with `penalty_constant == 0`, and keeps one record per row: `evaluation` of each
    /// `FeasiblePopulationCandidate` (so of every population row, initial row, and incumbent),
    /// `evaluation` of each `FeasiblePopulationIteration`, `final_evaluation` of the result, and
    /// `trial_evaluations` of the domain differential-evolution details. Each entry is the record
    /// of the observation behind the aligned value: a differential-evolution trial equal to its
    /// target takes its target's record, and a design served by the exact-design store takes the
    /// stored record. A `None` entry marks an objective that `InfeasibleObjectiveEvaluation::Skip`
    /// skipped, or an invoked nonfinite objective under `InvalidObjectivePolicy::Reject`.
    /// It changes no callback row count, no random draw, no design, and no status.
    /// Tradeoff: policy work and memory grow with the evaluated rows, and a policy error (for
    /// example a penalty that returns NaN) now stops the run also with `penalty_constant == 0`.
    /// Direct sampling and Pareto search keep no decomposition records, as in DesignOptPy, so they
    /// reject true before any draw or callback. DesignOptPy has the same option
    /// (`PopulationOptions.retain_evaluations`).
    pub retain_evaluations: bool,
}

impl Default for PopulationFeasibilityOptions {
    fn default() -> Self {
        Self {
            max_constraint_evaluations: None,
            integer_projection: IntegerProjection::TiesToEven,
            infeasible_spread: InfeasibleSpreadPolicy::ContinueSearch,
            constraint_selection: ConstraintSelection::FeasibleFirst,
            evaluation: EvaluationOptions::default(),
            infeasible_objective: InfeasibleObjectiveEvaluation::Evaluate,
            reuse_equal_designs: false,
            retain_evaluations: false,
        }
    }
}

/// One fully evaluated projected design, with original objective and physical residual evidence.
#[derive(Clone, Debug)]
pub struct FeasiblePopulationCandidate {
    /// Finite bounded design with each declared integer coordinate projected before evaluation.
    pub point: Array1<f64>,
    /// Original finite scalar. None means an invoked nonfinite objective under the Reject policy,
    /// or an objective that `objective_skipped` reports as not invoked.
    pub objective_value: Option<f64>,
    /// Merit, the scalar that `ConstraintSelection::ScalarMerit` ranks: the original objective plus
    /// the terms of `PopulationFeasibilityOptions::evaluation` at the residuals of this design.
    /// None when `objective_value` is None. Positive infinity when the objective is positive
    /// infinity or a residual rejects the design (`violation` is positive infinity), so a rejected
    /// design cannot win a scalar-merit ranking with a finite objective. Equals `objective_value`
    /// without merit terms, except that a rejecting residual gives positive infinity.
    /// `objective_value` stays the original objective in both modes. `FeasibleFirst` comparisons
    /// do not read the merit.
    pub merit: Option<f64>,
    /// True when `InfeasibleObjectiveEvaluation::Skip` skipped the objective at this design,
    /// because a residual violated its tolerance. False whenever the objective was invoked.
    pub objective_skipped: bool,
    /// Original residual vectors. Empty vectors mean that no constraint family was declared.
    pub residuals: ConstraintResiduals,
    /// True when the projected point passed the original inclusive box and integer-domain check.
    pub domain_feasible: bool,
    /// True when original residuals and the declared domain policy pass.
    /// Explicit continuous Sweep exempts box membership; domain_feasible still reports it.
    /// This flag does not imply that the objective observation is finite.
    pub physically_feasible: bool,
    /// Largest positive inequality or absolute equality residual, before applying tolerances.
    pub raw_violation: f64,
    /// Largest tolerance-adjusted excess. Infinity records an explicitly rejecting residual.
    pub violation: f64,
    /// Decomposition of `merit` (`ObjectiveEvaluation` of the `merit` module) when
    /// `PopulationFeasibilityOptions::retain_evaluations` is true: the design, `[objective_value]`
    /// as the base objective, the merit as `objective`, the residuals (`None` without a residual
    /// callback), and the penalty and barrier sums of `evaluation`, computed also at
    /// `penalty_constant == 0`. `record.objective` equals `merit`. `None` when the option is
    /// false, for a skipped objective, and for an invoked nonfinite objective under
    /// `InvalidObjectivePolicy::Reject`, whose merit is `None`. A candidate that the exact-design
    /// store serves keeps its stored record. DesignOptPy keeps these records in
    /// `population_evaluations` and `initial_population_evaluations`.
    pub evaluation: Option<ObjectiveEvaluation>,
}

/// Exact stopping evidence for an additive constrained/integer population solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeasiblePopulationStop {
    /// The configured finite range test of the ranked values passed: the original objectives, or
    /// the merits under `ConstraintSelection::ScalarMerit`. Feasibility remains a separate result flag.
    PopulationSpread,
    /// Successive finite best ranked values of a one-member population changed within tolerance.
    BestObjectiveChange,
    /// CMA-ES passed its sampling-scale test and the finite spread test of the ranked values.
    SamplingSpread,
    /// A caller's convergence criterion passed, and the feasibility gate of the selection mode
    /// passed. Physical qualification of the returned point remains separate.
    CustomConvergence,
    /// The physically feasible finite Pareto archive passed its stall criterion, the convergence test of
    /// Pareto search. It checks only that the archive stopped changing; it proves neither a complete
    /// front nor Pareto stationarity.
    ArchiveStall,
    /// Every coordinate has only one admissible represented value, and that value was evaluated.
    /// In differential evolution, particle swarm, the genetic algorithm, and CMA-ES, the design
    /// also has a finite ranked value or a skipped objective; otherwise they stop with
    /// `NoFiniteCandidate`.
    FixedDomain,
    /// A physically feasible incumbent with a finite ranked scalar reached the objective
    /// threshold: the direct-sampling threshold, the `PopulationOptions::objective_threshold` of
    /// differential evolution, particle swarm, and the genetic algorithm, or the hypervolume
    /// target of Pareto search.
    ObjectiveThreshold,
    /// The configured completed-generation count ended.
    MaxIterations,
    /// The next complete evaluation batch cannot fit the remaining constraint-call budget.
    MaxConstraintEvaluations,
    /// The shared total callback-row budget denied the next complete operation.
    MaxTotalEvaluations,
    /// All explicit samples were evaluated. This does not certify optimality.
    SamplesExhausted,
    /// The progress callback requested termination after a completed generation or batch.
    Stopped,
    /// Internal proposal arithmetic lost finite representable coordinates.
    NumericalError,
    /// No current member has a finite ranked value (the original objective, or the merit under
    /// `ScalarMerit`). The genetic algorithm stops so before parent selection, and an earlier
    /// incumbent remains available. Differential evolution, particle swarm, the genetic
    /// algorithm, and CMA-ES also stop so at a fixed domain whose only design has no finite
    /// ranked value.
    NoFiniteCandidate,
    /// CMA-ES had fewer finite offspring than its positive-weight parent count.
    InsufficientValidOffspring,
}

impl ParetoResult {
    /// Return the public status of this run. An unconstrained Pareto search has no constraints to qualify.
    pub fn public_status(&self) -> OptimizationStatus {
        self.status.status()
    }
}

impl FeasibleParetoResult {
    /// Return the public status: a nominal `Converged` or `ObjectiveThreshold` becomes `Infeasible`
    /// without a feasible design. A hypervolume target that stopped the search but that the checked
    /// archive no longer reaches gives `FinalObjectiveThresholdFailed`.
    pub fn public_status(&self) -> OptimizationStatus {
        match self.status.status() {
            OptimizationStatus::Converged | OptimizationStatus::ObjectiveThreshold
                if !self.feasible =>
            {
                OptimizationStatus::Infeasible
            }
            OptimizationStatus::ObjectiveThreshold
                if !reaches_target(self.hypervolume_target.as_ref(), self.final_hypervolume) =>
            {
                OptimizationStatus::FinalObjectiveThresholdFailed
            }
            status => status,
        }
    }
}

impl PopulationResult {
    /// Return the public status of this run. A scalar population has no constraints to qualify.
    pub fn public_status(&self) -> OptimizationStatus {
        self.status.status()
    }
}

impl FeasiblePopulationResult {
    /// Return the public status: a nominal `Converged` becomes `Infeasible` without a feasible design.
    /// `solver_status` keeps which test stopped the run.
    pub fn public_status(&self) -> OptimizationStatus {
        match self.status.status() {
            OptimizationStatus::Converged if !self.feasible => OptimizationStatus::Infeasible,
            status => status,
        }
    }
}

impl FeasiblePopulationStop {
    /// Return the public status of this termination reason, with the names of DesignOptPy.
    /// `as_str` keeps the detail of which test stopped the run, for the `solver_status` field.
    /// The Pareto archive stall is the convergence test of Pareto search, so it reports `Converged`.
    pub fn status(self) -> OptimizationStatus {
        match self {
            Self::PopulationSpread
            | Self::BestObjectiveChange
            | Self::SamplingSpread
            | Self::CustomConvergence
            | Self::FixedDomain
            | Self::ArchiveStall => OptimizationStatus::Converged,
            Self::ObjectiveThreshold => OptimizationStatus::ObjectiveThreshold,
            Self::MaxIterations => OptimizationStatus::MaxIterations,
            Self::MaxConstraintEvaluations | Self::MaxTotalEvaluations => {
                OptimizationStatus::MaxEvaluations
            }
            Self::SamplesExhausted => OptimizationStatus::EvaluationsCompleted,
            Self::Stopped => OptimizationStatus::Stopped,
            Self::NoFiniteCandidate | Self::InsufficientValidOffspring => {
                OptimizationStatus::NoFiniteCandidate
            }
            Self::NumericalError => OptimizationStatus::NumericalError,
        }
    }

    /// Return the stable lowercase name for this domain-solver termination reason.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PopulationSpread => "population_spread",
            Self::BestObjectiveChange => "best_objective_change",
            Self::SamplingSpread => "sampling_spread",
            Self::CustomConvergence => "custom_convergence",
            Self::NoFiniteCandidate => "no_finite_candidate",
            Self::ArchiveStall => "archive_stall",
            Self::FixedDomain => "fixed_domain",
            Self::ObjectiveThreshold => "objective_threshold",
            Self::MaxIterations => "max_iterations",
            Self::MaxConstraintEvaluations => "max_constraint_evaluations",
            Self::MaxTotalEvaluations => "max_evaluations",
            Self::SamplesExhausted => "samples_exhausted",
            Self::Stopped => "stopped",
            Self::NumericalError => "numerical_error",
            Self::InsufficientValidOffspring => "insufficient_valid_offspring",
        }
    }
}

/// Observe one completed domain-solver generation or sampling batch.
#[derive(Clone, Debug)]
pub struct FeasiblePopulationIteration {
    /// One-based completed generation or batch count.
    pub iteration: usize,
    /// Best physically feasible observation, preferring finite lower objectives over invalid ones.
    pub best_feasible: Option<FeasiblePopulationCandidate>,
    /// Lowest violation, breaking exact violation ties by finite lower objective.
    pub best_violation: Option<FeasiblePopulationCandidate>,
    /// Lowest-violation physically infeasible observation, or None when no such row was observed.
    pub best_infeasible: Option<FeasiblePopulationCandidate>,
    /// Lowest finite original objective, regardless of physical feasibility.
    pub best_objective: Option<FeasiblePopulationCandidate>,
    /// Lowest-merit observation so far. The first observation starts it, and only a strictly lower
    /// merit replaces it (a finite merit before positive infinity, any merit before None). It is the
    /// incumbent under `ConstraintSelection::ScalarMerit`.
    pub best_merit: Option<FeasiblePopulationCandidate>,
    /// Decomposition record of the incumbent of the selection mode after this generation, the
    /// design that the result would return now (`PopulationConvergenceState::optimum`). `None`
    /// unless `PopulationFeasibilityOptions::retain_evaluations` is true, and `None` when that
    /// incumbent has no record (see `FeasiblePopulationCandidate::evaluation`).
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Actual original callback invocations. All derivative and subproblem fields remain zero.
    pub counts: EvaluationCounts,
    /// Invoked nonfinite objective observations accepted under Reject.
    pub invalid_objectives: usize,
    /// True only when every current ranked value is finite and their range is within the active
    /// range tolerance: `convergence_tolerance` when it is set, else `population_tolerance`, the
    /// tolerance of the default stop test. False when both are None.
    /// The ranked values are the original objectives, or the merits under `ScalarMerit`.
    pub population_spread_satisfied: bool,
    /// Whether every current design satisfies its domain and original physical constraints.
    pub all_physical_feasible: bool,
    /// Optional fully evaluated current population. No speculative rows are included.
    pub population: Option<Vec<FeasiblePopulationCandidate>>,
    /// Optional differential donor/crossover/acceptance evidence. Direct sampling has no such model.
    pub details: Option<PopulationDetails>,
    /// Wall-clock seconds since the solve started.
    pub elapsed_seconds: f64,
}

/// Inspect every completed domain generation/batch and return true to request termination.
/// Callback invocation does not depend on retained history. No thread-safety bound is required.
pub type FeasiblePopulationProgressCallback<'a> =
    dyn FnMut(&FeasiblePopulationIteration) -> bool + 'a;

/// Return physically qualified incumbents without hiding infeasible or invalid evidence.
#[derive(Clone, Debug)]
pub struct FeasiblePopulationResult {
    /// Nominal termination before a shared nested callback denial overrides public status.
    pub solver_status: FeasiblePopulationStop,
    /// Planned projected initial designs, retained independently from evaluated rows.
    pub planned_initial_population: Option<Array2<f64>>,
    /// False means the initial or required final observation was unavailable.
    pub qualification_available: bool,
    /// Returned design. Under `FeasibleFirst`: the best feasible design when one exists, otherwise
    /// the lowest-violation observed design. Under `ScalarMerit`: the lowest-merit observed design
    /// (`best_merit`). None means no complete objective/constraint observation could fit the budgets.
    pub point: Option<Array1<f64>>,
    /// Original finite scalar at point, or None for unavailable/nonfinite objective evidence.
    /// It is the original objective in both selection modes, not the merit.
    pub objective_value: Option<f64>,
    /// True when point satisfies the declared domain policy and original residual tolerances.
    /// Read outside_points and candidate domain_feasible to distinguish an explicit continuous sweep.
    pub feasible: bool,
    /// Largest raw excess (tolerance zero) of the candidate at `point`: the largest of its
    /// `raw_violation` (in residual units), its bound excess `max(lower - x, x - upper, 0)`, and,
    /// for declared integer coordinates, `|x - round(x)|` (in design units). `0.0` for a design
    /// inside the domain without constraints, `+inf` for a rejecting residual. `None` when
    /// `point` has no evaluated candidate or qualification is unavailable. Every solver returns
    /// a design inside the domain, except direct sampling of an explicit sweep row outside it,
    /// which is not physically feasible and so reports its positive excess. DesignOptPy has the
    /// same result field.
    pub constraint_violation: Option<f64>,
    /// True only after a qualified stop, with a physically feasible returned point and a finite
    /// original objective at it.
    ///
    /// Under `FeasibleFirst`, a `PopulationSpread` stop qualifies when the final population passes
    /// the spread test with the tolerance of the stop test (`convergence_tolerance`, else
    /// `population_tolerance`) and every final member is physically feasible. A `BestObjectiveChange`,
    /// `SamplingSpread`, or `CustomConvergence` stop qualifies when every final member is physically
    /// feasible. Under `ScalarMerit`, a `PopulationSpread` stop qualifies when the final merits pass
    /// the spread test, and the other three convergence stops qualify without a member condition.
    /// `FixedDomain` and the feasible `ObjectiveThreshold` (of direct sampling, or of
    /// `PopulationOptions::objective_threshold` in DE, PSO, and GA) qualify in both modes.
    /// Infeasible stops under `StopWithEvidence`, budgets, callbacks, and sample exhaustion never
    /// report success.
    pub success: bool,
    /// Exact numerical or budget stopping reason, independent of physical feasibility.
    pub status: FeasiblePopulationStop,
    /// Best physically feasible observation. Its objective can be None if every feasible scalar was invalid.
    pub best_feasible: Option<FeasiblePopulationCandidate>,
    /// Lowest violation among all observed designs, including physically feasible observations.
    pub best_violation: Option<FeasiblePopulationCandidate>,
    /// Lowest-violation physically infeasible observation, retained even after feasibility is found.
    pub best_infeasible: Option<FeasiblePopulationCandidate>,
    /// Lowest finite scalar regardless of feasibility. This is diagnostic and need not equal point.
    pub best_objective: Option<FeasiblePopulationCandidate>,
    /// Lowest-merit observation. The first observation starts it, and only a strictly lower merit
    /// replaces it (a finite merit before positive infinity, any merit before None), so it exists
    /// after any observation. It selects `point` under `ScalarMerit` and is diagnostic otherwise.
    pub best_merit: Option<FeasiblePopulationCandidate>,
    /// Decomposition record of the observation that `point` returns. `None` unless
    /// `PopulationFeasibilityOptions::retain_evaluations` is true, without an observation (a
    /// denied initial population), and when that observation has no record (see
    /// `FeasiblePopulationCandidate::evaluation`). A mapped workflow keeps its own response record
    /// in `MappedOptimizationResult::final_evaluation`, a field of another type.
    pub final_evaluation: Option<ObjectiveEvaluation>,
    /// Invoked original objective and residual callbacks, charged separately.
    pub counts: EvaluationCounts,
    /// Number of nonfinite objective observations under Reject.
    pub invalid_objectives: usize,
    /// Designs that reused the stored observation of an equal design under `reuse_equal_designs`,
    /// without a callback. Zero when the option is off.
    pub reused_evaluations: usize,
    /// Completed generations/batches, independent of history retention.
    pub n_iterations: usize,
    /// Whether the final current ranked values passed the spread test with the active range
    /// tolerance (`convergence_tolerance`, else `population_tolerance`): the original objectives,
    /// or the merits under `ScalarMerit`.
    pub population_spread_satisfied: bool,
    /// Whether every final current design passed domain and physical feasibility checks.
    pub all_physical_feasible: bool,
    /// Original finite box retained to interpret physical evidence.
    pub bounds: DesignBox,
    /// Declared integer coordinates in caller order.
    pub integer_variables: Vec<usize>,
    /// Physical tolerance vectors, or None when no constraint callback was declared.
    pub constraint_tolerances: Option<ConstraintTolerances>,
    /// Applied integer rounding policy.
    pub integer_projection: IntegerProjection,
    /// Explicit sampling policy. Other methods use Reject and require bounded designs.
    pub outside_points: SamplingOutsidePolicy,
    /// Optional evaluated initialization rows. Direct sampling retains its first observed row here.
    pub initial_population: Option<Vec<FeasiblePopulationCandidate>>,
    /// Optional evaluated final population. Direct sampling retains every processed row here.
    pub final_population: Option<Vec<FeasiblePopulationCandidate>>,
    /// Optional retained completed-generation/batch records.
    pub history: Vec<FeasiblePopulationIteration>,
    /// Total wall-clock execution time in seconds.
    pub elapsed_seconds: f64,
    /// Copy of the generator before the first draw of this run, when the generator is a
    /// `ChaCha8Rng`. Passing a clone of it as the generator, with the same inputs, options, and
    /// deterministic callbacks, repeats the run. `None` for another generator type, and for direct
    /// sampling of explicit points, which draws nothing. Native seeds do not reproduce NumPy samples.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Minimize a scalar with differential evolution over a mixed continuous/integer box, with the
/// constraint selection of `feasibility` (feasible-first by default).
///
/// `problem` supplies the original objective, box, optional physical constraints, and integer indices.
/// `initial` supplies feasible-box real rows; integer coordinates are projected before either callback.
/// Existing options keep the same donor, crossover, objective cap, and history defaults.
/// `feasibility` declares a separate constraint cap, integer rounding, spread policy, and
/// constraint selection. The caller owns mutable RNG state and the optional progress callback.
/// Return evaluated best-feasible, best-violation, best-infeasible, best-objective, and best-merit
/// evidence.
///
/// Under `FeasibleFirst`, feasible trials beat infeasible targets. Feasible pairs compare finite
/// objectives first. Infeasible pairs compare the largest tolerance-adjusted excess, then their
/// finite objectives. This search path differs from a scalar penalty, so results move, and a run can
/// use more evaluations, because objective agreement alone cannot stop an infeasible population.
/// Under `ScalarMerit`, a trial replaces its target when its merit is strictly lower, and no
/// feasibility condition gates the replacement or the convergence stop.
/// Reserve both original callback slots before evaluating each selected batch. By default, evaluate
/// the original objective first and the constraints second. `feasibility.infeasible_objective`
/// can evaluate the constraints first and skip the objective at a design that violates them.
/// Callback failures propagate without reclassification.
/// Integer projection occurs after feasible donor shortening and crossover. Repeated lattice designs
/// remain separate population rows and, by default, consume actual callback calls;
/// `feasibility.reuse_equal_designs` reuses their stored observations. This does not enumerate the lattice.
/// By default (`FeasibleFirst` with `ContinueSearch`), objective spread cannot stop a population
/// containing physically infeasible members.
pub fn differential_evolution_with_domain(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &DifferentialEvolutionOptions,
    feasibility: &PopulationFeasibilityOptions,
    progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    differential_evolution_with_callbacks(
        problem,
        initial,
        rng,
        options,
        feasibility,
        &mut PopulationCallbacks::default(),
        progress,
    )
}

/// Run mixed-domain differential evolution with native initialization and convergence hooks.
/// Inputs and outputs follow differential_evolution_with_domain, including its constraint selection.
/// The sampler fills only missing rows. The criterion receives immutable previous/current
/// observations, and the feasibility gate of `PopulationCallbacks::convergence` applies to its
/// decision. Callback failures propagate unchanged.
#[allow(clippy::too_many_arguments)]
pub fn differential_evolution_with_callbacks(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &DifferentialEvolutionOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    if callbacks.velocity_sampling.is_some() {
        return input_error("velocity sampling is supported only by particle swarm");
    }
    validate_feasibility_options(feasibility, true)?;

    validate_population(problem.bounds, initial, &options.population, 4)?;
    positive(options.mutation_factor, "mutation_factor")?;
    if options.mutation_factor > 2.0 {
        return input_error("mutation_factor must lie in (0, 2]");
    }
    probability(options.crossover_probability, "crossover_probability")?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let mut run = PhysicalPopulationRun::new(&options.population, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);
    let n = options.population.population_size;
    let d = problem.bounds.dimension();
    let (mut state, initial_stop) =
        initialize_physical(problem, initial, rng, &domain, &mut run, callbacks)?;
    let mut status = initial_stop.unwrap_or(FeasiblePopulationStop::MaxIterations);
    let initial_state = state.clone();
    if state.len() == n {
        if domain.is_fixed(problem.bounds) {
            status = fixed_domain_stop(&state, feasibility.constraint_selection);
        } else if initial_stop.is_none() {
            for iteration in 1..=options.population.max_iterations {
                // Only a custom convergence callback reads the previous population.
                let previous = callbacks.convergence.is_some().then(|| state.clone());
                let previous_best = physical_incumbent(&run).cloned();
                let starting = Array2::from_shape_fn((n, d), |(i, j)| state[i].point[j]);
                let mut donors = starting.clone();
                let mut trials = starting.clone();
                let mut sources = Vec::with_capacity(n);
                let mut donor_coordinates = Array2::from_elem((n, d), false);
                // The crossover draws; NaN marks a coordinate without a draw.
                let mut factors = Array2::from_elem((n, d), f64::NAN);
                let mut evaluate = vec![false; n];
                let mut forced_coordinates = Vec::with_capacity(n);
                for row in 0..n {
                    let indices = distinct_three_excluding(n, row, rng);
                    let [a, b, c] = indices;
                    sources.push(indices);
                    let factor = options.mutation_factor;
                    for column in 0..d {
                        let difference = starting[(b, column)] - starting[(c, column)];
                        donors[(row, column)] = (starting[(a, column)] + factor * difference)
                            .clamp(
                                problem.bounds.lower()[column],
                                problem.bounds.upper()[column],
                            );
                    }
                    // Both strategies draw the row value; only whole-vector crossover reads it.
                    let row_draw = rng.random::<f64>();
                    let whole = row_draw < options.crossover_probability;
                    let forced = if options.crossover == DifferentialCrossover::Binomial {
                        Some(rng.random_range(0..d))
                    } else {
                        None
                    };
                    let projected_donor = domain.project(donors.row(row), problem.bounds)?;
                    donors.row_mut(row).assign(&projected_donor);
                    forced_coordinates.push(forced);
                    for column in 0..d {
                        let use_donor = match options.crossover {
                            DifferentialCrossover::WholeVector => {
                                factors[(row, column)] = row_draw;
                                whole
                            }
                            // The forced coordinate takes the donor without a draw.
                            DifferentialCrossover::Binomial => {
                                forced == Some(column) || {
                                    let draw = rng.random::<f64>();
                                    factors[(row, column)] = draw;
                                    draw < options.crossover_probability
                                }
                            }
                        };
                        donor_coordinates[(row, column)] = use_donor;
                        if use_donor {
                            trials[(row, column)] = donors[(row, column)];
                        }
                    }
                    let projected = domain.project(trials.row(row), problem.bounds)?;
                    trials.row_mut(row).assign(&projected);
                    evaluate[row] = trials.row(row) != starting.row(row);
                }
                // Reserve only the changed trials that need a call.
                let required = run
                    .reuse_flags(
                        (0..n)
                            .filter(|&row| evaluate[row])
                            .map(|row| trials.row(row)),
                    )
                    .iter()
                    .filter(|reused| !**reused)
                    .count();
                if let Some(stop) = run.reserve_batch(required, problem.constraints.is_some()) {
                    status = stop;
                    break;
                }
                // The changed trials are independent, so they form one callback batch per channel.
                let changed: Vec<usize> = (0..n).filter(|&row| evaluate[row]).collect();
                let observed =
                    run.evaluate_rows(problem, &domain, trials.select(Axis(0), &changed).view())?;
                let mut accepted = vec![false; n];
                // An unchanged trial is its target, so it starts with the target's record.
                let mut trial_evaluations = (feasibility.retain_evaluations
                    && options.population.history.algorithm_details)
                    .then(|| {
                        state
                            .iter()
                            .map(|target| target.evaluation.clone())
                            .collect::<Vec<_>>()
                    });
                for (&row, trial) in changed.iter().zip(observed) {
                    if let Some(records) = trial_evaluations.as_mut() {
                        records[row] = trial.evaluation.clone();
                    }
                    if candidate_better(&trial, &state[row], feasibility.constraint_selection) {
                        state[row] = trial;
                        accepted[row] = true;
                    }
                }
                let details = options.population.history.algorithm_details.then(|| {
                    let (base_vectors, difference_vectors) = mutation_vectors(&starting, &sources);
                    PopulationDetails::DifferentialEvolution {
                        starting_population: starting,
                        donor_indices: sources,
                        base_vectors,
                        difference_vectors,
                        donors,
                        trials,
                        trial_evaluations,
                        donor_coordinates,
                        recombination_factors: factors,
                        forced_coordinates,
                        accepted,
                    }
                });
                if run.record(iteration, &state, details, &mut progress) {
                    status = FeasiblePopulationStop::Stopped;
                    break;
                }
                if run.threshold_reached() {
                    status = FeasiblePopulationStop::ObjectiveThreshold;
                    break;
                }
                if let Some(stop) = physical_convergence(
                    &run,
                    &state,
                    previous.as_deref(),
                    previous_best.as_ref(),
                    iteration,
                    callbacks,
                )? {
                    status = stop;
                    break;
                }
            }
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}

/// Decide how explicit direct-sampling rows outside the original box are treated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SamplingOutsidePolicy {
    /// Reject outside explicit rows before callback work. This is the default.
    #[default]
    Reject,
    /// Evaluate continuous explicit rows unchanged, with residual-only physical qualification.
    /// With declared integer coordinates, project every coordinate to the original bounded lattice.
    Sweep,
}

/// Additional direct-sampling input policies. Existing sampling defaults remain unchanged.
#[derive(Clone, Debug, Default)]
pub struct DirectSamplingOptions {
    /// Policy for explicit points. Generated samples are always projected to the original domain.
    pub outside_points: SamplingOutsidePolicy,
}

/// Compare explicit or generated mixed-domain designs using original physical feasibility first.
///
/// Inputs mirror brute_force_sampling, with PopulationProblem and explicit feasibility policies.
/// Project declared integer coordinates before each constraint/objective pair. Reject integer bounds
/// with no admissible integer before drawing samples or invoking models. Explicit rows must be finite
/// and inside the original box before projection. They do not override either callback budget.
/// Return original residuals, separate callback counts, and best-feasible/violation/objective evidence.
/// By default, evaluate the original objective first and the constraints second for every reserved
/// design. `feasibility.infeasible_objective` can evaluate the constraints first and skip the
/// objective at a design that violates them.
/// Check a finite objective threshold only after a completed batch and only at a physically feasible
/// finite incumbent. Finishing samples or exhausting either independent budget is unsuccessful.
/// With automatic batching, a short final budget batch is still evaluated. Explicit batch sizes
/// preserve complete-batch stopping and can leave unused budget.
/// A batch record keeps only the candidates of its own batch in `population`, so the records
/// together hold every evaluated design once. Its spread and physical checks read every evaluated row.
/// Direct sampling ranks feasible first only: `ConstraintSelection::ScalarMerit` is an input error,
/// and so is a merit term or a scalarizer of `feasibility.evaluation`.
pub fn brute_force_sampling_with_domain(
    problem: &mut PopulationProblem<'_, '_>,
    points: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &BruteForceOptions,
    feasibility: &PopulationFeasibilityOptions,
    progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    brute_force_sampling_with_callbacks(
        problem,
        points,
        rng,
        options,
        feasibility,
        &DirectSamplingOptions::default(),
        &mut PopulationCallbacks::default(),
        progress,
    )
}

/// Compare direct samples with optional missing-row sampling and an explicit outside-box policy.
/// Inputs and outputs follow brute_force_sampling_with_domain. `options.initial_designs` holds initial
/// generated-mode rows, and extension selects Reject or Sweep. Explicit points replace that initial set
/// and bypass the sampler. By default, the sampler (`callbacks.sampling`, else `options.sampling`)
/// runs once for all missing rows before the first batch, and not at all when the initial set is
/// complete. With `options.lazy_sampling`, it runs once per batch that needs generated rows, with
/// that batch's positive missing count, after the reservation of the batch (before it under
/// `reuse_equal_designs`, which needs the rows to reserve); see `BruteForceOptions::lazy_sampling`.
/// `lazy_sampling` with explicit points is an input error before any draw or callback.
/// Continuous Sweep rows remain unchanged and use residual-only qualification; domain_feasible still
/// reports their true box membership. Integer Sweep projects every coordinate, matching Python.
/// Generated samples always project to the bounded domain. Both original work caps remain hard.
#[allow(clippy::too_many_arguments)]
pub fn brute_force_sampling_with_callbacks(
    problem: &mut PopulationProblem<'_, '_>,
    points: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &BruteForceOptions,
    feasibility: &PopulationFeasibilityOptions,
    extension: &DirectSamplingOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    if callbacks.velocity_sampling.is_some() {
        return input_error("velocity sampling is supported only by particle swarm");
    }
    validate_feasibility_options(feasibility, false)?;

    validate_widths(problem.bounds)?;
    validate_history(&options.history)?;
    if callbacks.convergence.is_some() {
        return input_error(
            "direct sampling uses threshold or exhaustion, not population convergence callbacks",
        );
    }
    if extension.outside_points == SamplingOutsidePolicy::Reject {
        validate_initial(problem.bounds, points, usize::MAX)?;
    } else if points.is_some_and(|x| {
        x.ncols() != problem.bounds.dimension() || x.iter().any(|v| !v.is_finite())
    }) {
        return input_error(
            "explicit sweep points must be a finite matrix matching the box dimension",
        );
    }
    if points.is_none() {
        validate_initial(
            problem.bounds,
            options.initial_designs.as_ref().map(|x| x.view()),
            options.max_evaluations,
        )?;
    }
    if options.batch_size == Some(0) {
        return input_error("batch_size must be positive when supplied");
    }
    if options.objective_threshold.is_some_and(f64::is_nan) {
        return input_error("objective_threshold must not be NaN");
    }
    if points.is_some() && options.lazy_sampling {
        return input_error(LAZY_SAMPLING_WITH_POINTS);
    }
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let planned = points.map_or(options.max_evaluations, |x| x.nrows());
    let objective_count = planned.min(options.max_evaluations);
    // Plan the requested sample set before callback admission. Constraint caps do not resize batches.
    let pair_count = objective_count;
    // Explicit points draw nothing, so only generated mode records the generator.
    let rng_state = points.is_none().then(|| copy_rng_state(&*rng)).flatten();
    let lazy = options.lazy_sampling;
    let dimension = problem.bounds.dimension();
    let mut candidates = if let Some(points) = points {
        points
            .slice_axis(Axis(0), Slice::from(..pair_count))
            .to_owned()
    } else {
        let initial = options.initial_designs.as_ref();
        let supplied = initial.map_or(0, |x| x.nrows()).min(pair_count);
        let kept = initial.map(|x| x.slice_axis(Axis(0), Slice::from(..supplied)));
        if lazy {
            // Only the supplied initial rows exist before the first batch.
            kept.map_or_else(|| Array2::zeros((0, dimension)), |rows| rows.to_owned())
        } else if let Some(sampler) = callbacks
            .sampling
            .as_mut()
            .filter(|_| supplied < pair_count)
        {
            let sampled = sampler(problem.bounds, pair_count - supplied, rng)?;
            if sampled.dim() != (pair_count - supplied, problem.bounds.dimension())
                || sampled.iter().any(|x| !x.is_finite())
            {
                return input_error(
                    "direct sampler must return the requested finite design matrix",
                );
            }
            let mut candidates = Array2::zeros((pair_count, problem.bounds.dimension()));
            if let Some(kept) = kept {
                candidates
                    .slice_axis_mut(Axis(0), Slice::from(..supplied))
                    .assign(&kept);
            }
            candidates
                .slice_axis_mut(Axis(0), Slice::from(supplied..))
                .assign(&sampled);
            candidates
        } else {
            initial_designs(problem.bounds, kept, pair_count, options.sampling, rng)?
        }
    };
    let batch = options
        .batch_size
        .unwrap_or_else(|| (pair_count as f64).sqrt().ceil() as usize)
        .max(1);
    let shared = PopulationOptions {
        population_size: pair_count.max(1),
        max_iterations: usize::MAX,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        population_tolerance: None,
        convergence_tolerance: None,
        invalid_objective: options.invalid_objective,
        sampling: options.sampling,
        retain_populations: options.retain_populations,
        history: options.history.clone(),
        // Sampling tests its own BruteForceOptions::objective_threshold.
        objective_threshold: None,
    };
    let mut run = PhysicalPopulationRun::new(&shared, feasibility);
    run.initial_rng_state = rng_state;
    run.outside_points = extension.outside_points;
    run.allow_outside =
        points.is_some() && extension.outside_points == SamplingOutsidePolicy::Sweep;
    let allow_outside = run.allow_outside;
    let bounds = problem.bounds;
    // The plan holds the projected rows of `candidates`; a lazy run knows them only at the end.
    let project_plan = |candidates: &Array2<f64>| -> Result<Array2<f64>> {
        let mut plan = candidates.clone();
        if !allow_outside {
            for mut row in plan.rows_mut() {
                let point = domain.project(row.view(), bounds)?;
                row.assign(&point);
            }
        }
        Ok(plan)
    };
    if !lazy {
        run.initial_plan = Some(project_plan(&candidates)?);
    }
    // Without the exact-design store, every lazy batch row needs a call, so the batch is reserved
    // before it is drawn. With the store, the reservation needs the projected rows first.
    let reserve_before_draw = lazy && !feasibility.reuse_equal_designs;
    let has_constraints = problem.constraints.is_some();
    let mut state = Vec::with_capacity(pair_count);
    let mut processed = 0usize;
    let mut iteration = 0;
    let mut status = if points.is_some() && planned < options.max_evaluations {
        FeasiblePopulationStop::SamplesExhausted
    } else {
        FeasiblePopulationStop::MaxTotalEvaluations
    };
    while processed < pair_count {
        let remaining = pair_count - processed;
        let count = batch.min(remaining);
        let end = processed + count;
        if reserve_before_draw && let Some(stop) = run.reserve_batch(count, has_constraints) {
            status = stop;
            break;
        }
        if lazy && end > candidates.nrows() {
            // The remaining initial designs come first; one sampler call fills the rest.
            let missing = end - candidates.nrows();
            let generated = if let Some(sampler) = callbacks.sampling.as_mut() {
                let sampled = sampler(problem.bounds, missing, rng)?;
                if sampled.dim() != (missing, dimension) || sampled.iter().any(|x| !x.is_finite()) {
                    return input_error(
                        "direct sampler must return the requested finite design matrix",
                    );
                }
                sampled
            } else {
                initial_designs(problem.bounds, None, missing, options.sampling, rng)?
            };
            candidates
                .append(Axis(0), generated.view())
                .expect("generated rows have the box dimension");
        }
        let mut points = candidates
            .slice_axis(Axis(0), Slice::from(processed..end))
            .to_owned();
        if !allow_outside {
            for mut point in points.rows_mut() {
                let projected = domain.project(point.view(), problem.bounds)?;
                point.assign(&projected);
            }
        }
        if !reserve_before_draw {
            // Reserve only the batch designs that need a call.
            let required = run
                .reuse_flags(points.rows())
                .iter()
                .filter(|reused| !**reused)
                .count();
            if let Some(stop) = run.reserve_batch(required, has_constraints) {
                status = stop;
                break;
            }
        }
        // The samples of one batch are independent, so they form one callback batch per channel.
        state.extend(run.evaluate_rows(problem, &domain, points.view())?);
        let first = processed;
        processed = end;
        iteration += 1;
        // A batch record holds only the rows of its own batch, so the records together hold every
        // evaluated sample exactly once. The physical checks of the record still read every row.
        if run.record_rows(iteration, &state, &state[first..], None, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        if options.objective_threshold.is_some_and(|target| {
            run.best_feasible
                .as_ref()
                .and_then(|x| x.objective_value)
                .is_some_and(|value| value <= target)
        }) {
            status = FeasiblePopulationStop::ObjectiveThreshold;
            break;
        }
    }
    if lazy {
        // The supplied initial rows and every generated row, also a generated denied batch.
        run.initial_plan = Some(project_plan(&candidates)?);
    }
    let initial = state.first().cloned().into_iter().collect();
    Ok(run.finish(problem, initial, state, status))
}

/// Validated represented integer intervals, independent of callback lifetimes.
struct IntegerDomain {
    intervals: Vec<(usize, f64, f64)>,
    projection: IntegerProjection,
}

impl IntegerDomain {
    /// Check integer indices, nonempty integer intervals, and constraint tolerance configuration.
    fn new(problem: &PopulationProblem<'_, '_>, projection: IntegerProjection) -> Result<Self> {
        let domain = Self::from_parts(problem.bounds, &problem.integer_variables, projection)?;
        if let Some(constraints) = problem.constraints.as_ref() {
            ConstraintTolerances::new(
                constraints.tolerances.inequality.clone(),
                constraints.tolerances.equality.clone(),
            )?;
        }
        Ok(domain)
    }

    /// Check finite-box integer intervals independently of a scalar or vector objective callback.
    fn from_parts(
        bounds: &DesignBox,
        integer_variables: &[usize],
        projection: IntegerProjection,
    ) -> Result<Self> {
        let mut used = vec![false; bounds.dimension()];
        let mut intervals = Vec::with_capacity(integer_variables.len());
        for &index in integer_variables {
            if index >= used.len() || used[index] {
                return input_error(
                    "integer_variables must contain distinct in-range zero-based indices",
                );
            }
            used[index] = true;
            let lower = bounds.lower()[index].ceil();
            let upper = bounds.upper()[index].floor();
            if lower > upper {
                return input_error("an integer coordinate has no integer inside its bounds");
            }
            intervals.push((index, lower, upper));
        }
        Ok(Self {
            intervals,
            projection,
        })
    }

    /// Copy a finite box proposal, round integer coordinates, and clip to the admissible integer intervals.
    fn project(&self, point: ArrayView1<'_, f64>, bounds: &DesignBox) -> Result<Array1<f64>> {
        if point.len() != bounds.dimension() || point.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Numerical(
                "domain projection requires finite dimension-matched proposals".into(),
            ));
        }
        let mut projected = point.to_owned();
        for (i, x) in projected.iter_mut().enumerate() {
            *x = x.clamp(bounds.lower()[i], bounds.upper()[i]);
        }
        for &(index, lower, upper) in &self.intervals {
            projected[index] = match self.projection {
                IntegerProjection::TiesToEven => projected[index].round_ties_even(),
                IntegerProjection::TiesAwayFromZero => projected[index].round(),
            }
            .clamp(lower, upper);
        }
        Ok(projected)
    }

    /// Verify one already projected finite point against original box and represented integer restrictions.
    fn contains(&self, point: ArrayView1<'_, f64>, bounds: &DesignBox) -> bool {
        point.len() == bounds.dimension()
            && point
                .iter()
                .enumerate()
                .all(|(i, x)| x.is_finite() && *x >= bounds.lower()[i] && *x <= bounds.upper()[i])
            && self.intervals.iter().all(|&(i, lower, upper)| {
                point[i] >= lower && point[i] <= upper && point[i].fract() == 0.0
            })
    }

    /// Return true when every continuous coordinate is fixed and each integer interval has one value.
    fn is_fixed(&self, bounds: &DesignBox) -> bool {
        (0..bounds.dimension()).all(|i| {
            self.intervals
                .iter()
                .find(|&&(index, _, _)| index == i)
                .map_or(
                    bounds.lower()[i] == bounds.upper()[i],
                    |&(_, lower, upper)| lower == upper,
                )
        })
    }
}

/// Keep domain-solver callback accounting and evidence separate from differential mutation decisions.
struct PhysicalPopulationRun<'options> {
    ledger: EvaluationLedger,
    reservation: Option<EvaluationReservation>,
    reserved_rows: usize,
    options: &'options PopulationOptions,
    feasibility: &'options PopulationFeasibilityOptions,
    counts: EvaluationCounts,
    invalid: usize,
    completed: usize,
    best_feasible: Option<FeasiblePopulationCandidate>,
    best_violation: Option<FeasiblePopulationCandidate>,
    best_infeasible: Option<FeasiblePopulationCandidate>,
    best_objective: Option<FeasiblePopulationCandidate>,
    /// Lowest-merit observation; the incumbent under `ConstraintSelection::ScalarMerit`.
    best_merit: Option<FeasiblePopulationCandidate>,
    history: VecDeque<FeasiblePopulationIteration>,
    initial_plan: Option<Array2<f64>>,
    started: Instant,
    outside_points: SamplingOutsidePolicy,
    allow_outside: bool,
    /// Evaluated candidates by exact design key. Present only under `reuse_equal_designs`.
    observations: Option<HashMap<Vec<u64>, FeasiblePopulationCandidate>>,
    /// Designs that reused a stored observation without a callback.
    reused: usize,
    /// Generator copy taken before the first draw; the entry point sets it.
    initial_rng_state: Option<ChaCha8Rng>,
    /// True when `feasibility.evaluation` adds a merit term, so a merit needs the merit formula.
    merit_terms: bool,
}

impl<'options> PhysicalPopulationRun<'options> {
    /// Return whether the incumbent of the selection mode reached `objective_threshold`.
    ///
    /// The incumbent (`physical_incumbent`) must be physically feasible, and its ranked scalar
    /// (`ranked_value`: the objective under `FeasibleFirst`, the merit under `ScalarMerit`) must be
    /// finite and at or below the target. So an infeasible low-merit incumbent never stops a
    /// scalar-merit run. `None` and `Some(-inf)` never stop the run.
    fn threshold_reached(&self) -> bool {
        let Some(target) = self.options.objective_threshold else {
            return false;
        };
        physical_incumbent(self).is_some_and(|best| {
            best.physically_feasible
                && ranked_value(best, self.feasibility.constraint_selection)
                    .is_some_and(|value| value.is_finite() && value <= target)
        })
    }

    /// Start zero-count original-model work with the existing scalar controls and new domain policies.
    fn new(
        options: &'options PopulationOptions,
        feasibility: &'options PopulationFeasibilityOptions,
    ) -> Self {
        Self {
            ledger: options
                .evaluation_ledger
                .clone()
                .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default())),
            reservation: None,
            reserved_rows: 0,
            options,
            feasibility,
            counts: EvaluationCounts::default(),
            invalid: 0,
            completed: 0,
            best_feasible: None,
            best_violation: None,
            best_infeasible: None,
            best_objective: None,
            best_merit: None,
            history: VecDeque::new(),
            initial_plan: None,
            started: Instant::now(),
            outside_points: SamplingOutsidePolicy::Reject,
            allow_outside: false,
            observations: feasibility.reuse_equal_designs.then(HashMap::new),
            reused: 0,
            initial_rng_state: None,
            merit_terms: !merit_term_names(&feasibility.evaluation).is_empty(),
        }
    }

    /// Return one flag per design: true when the design will reuse an observation.
    /// A design reuses an observation when the map holds an equal design, or when an equal design
    /// comes earlier in the same list, because that one is evaluated and stored first.
    /// Every flag is false when `reuse_equal_designs` is off.
    fn reuse_flags<'a>(&self, points: impl IntoIterator<Item = ArrayView1<'a, f64>>) -> Vec<bool> {
        let Some(observations) = self.observations.as_ref() else {
            return points.into_iter().map(|_| false).collect();
        };
        let mut batch = std::collections::HashSet::new();
        points
            .into_iter()
            .map(|point| {
                let key = owned_design_key(point);
                observations.contains_key(&key) || !batch.insert(key)
            })
            .collect()
    }

    /// Return which independent hard cap cannot reserve count complete original-model observations.
    fn budget_stop(&self, count: usize, has_constraints: bool) -> Option<FeasiblePopulationStop> {
        let requested = count.checked_mul(if has_constraints { 2 } else { 1 });
        if self.ledger.exhausted()
            || requested.is_none_or(|rows| {
                rows > rows_left(self.options.max_evaluations, self.ledger.counts().total())
            })
        {
            return Some(FeasiblePopulationStop::MaxTotalEvaluations);
        }
        if has_constraints
            && count
                > rows_left(
                    self.feasibility.max_constraint_evaluations,
                    self.ledger.counts().constraints,
                )
        {
            return Some(FeasiblePopulationStop::MaxConstraintEvaluations);
        }
        None
    }

    /// Reserve a complete paired observation batch before either callback channel starts.
    /// The rows that the previous batch reserved but did not use are released first.
    fn reserve_batch(
        &mut self,
        count: usize,
        has_constraints: bool,
    ) -> Option<FeasiblePopulationStop> {
        if let Some(stop) = self.budget_stop(count, has_constraints) {
            return Some(stop);
        }
        self.reservation = None;
        match self
            .ledger
            .reserve(count, if has_constraints { count } else { 0 })
        {
            Ok(reservation) => {
                self.reservation = Some(reservation);
                self.reserved_rows = count;
                None
            }
            Err(_) => Some(FeasiblePopulationStop::MaxTotalEvaluations),
        }
    }

    /// Invoke the original objective and the physical constraints at one fully projected design.
    ///
    /// By default the objective runs first and the constraints second. Under
    /// `InfeasibleObjectiveEvaluation::Skip` the constraints run first, and the objective runs
    /// only when every residual meets its tolerance. Under `reuse_equal_designs`, an equal design
    /// that was evaluated before returns its stored candidate without a callback or a reserved row.
    /// Otherwise the design uses one reserved row per invoked callback.
    fn evaluate(
        &mut self,
        problem: &mut PopulationProblem<'_, '_>,
        domain: &IntegerDomain,
        point: Array1<f64>,
    ) -> Result<FeasiblePopulationCandidate> {
        let key = self
            .observations
            .as_ref()
            .map(|_| owned_design_key(point.view()));
        if let Some((observations, key)) = self.observations.as_ref().zip(key.as_ref())
            && let Some(known) = observations.get(key)
        {
            self.reused += 1;
            return Ok(known.clone());
        }
        if self.reserved_rows == 0
            && self
                .reserve_batch(1, problem.constraints.is_some())
                .is_some()
        {
            return input_error("internal domain-solver reservation exceeded a callback cap");
        }
        let domain_feasible = domain.contains(point.view(), problem.bounds);
        if !domain_feasible && !self.allow_outside {
            return Err(DesignOptError::Numerical(
                "a projected proposal failed domain verification".into(),
            ));
        }
        let constraints_first =
            self.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip;
        let mut scalar = None;
        if !constraints_first {
            self.reservation
                .as_mut()
                .expect("paired operation was reserved")
                .begin_objective(1)?;
            self.counts = self.ledger.counts();
            scalar = Some(problem.objective.evaluate(point.view())?);
        }
        let (residuals, physical, violation) =
            if let Some(constraints) = problem.constraints.as_mut() {
                self.reservation
                    .as_mut()
                    .expect("paired operation was reserved")
                    .begin_constraints(1)?;
                self.counts = self.ledger.counts();
                let residuals = constraints.evaluate(point.view())?;
                let feasible = residuals.feasible(&constraints.tolerances)?;
                let violation = physical_violation(&residuals, &constraints.tolerances);
                (residuals, feasible, violation)
            } else {
                (
                    ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))?,
                    true,
                    0.0,
                )
            };
        // Constraints first: the objective of a design that violates a residual is not needed.
        if constraints_first && physical {
            self.reservation
                .as_mut()
                .expect("paired operation was reserved")
                .begin_objective(1)?;
            self.counts = self.ledger.counts();
            scalar = Some(problem.objective.evaluate(point.view())?);
        }
        self.reserved_rows -= 1;
        self.counts = self.ledger.counts();
        self.record_candidate(
            point,
            domain_feasible,
            scalar,
            (residuals, physical, violation),
            problem.constraints.is_some(),
            key,
        )
    }

    /// Evaluate the rows of one admitted batch and return one candidate per row, in row order.
    ///
    /// By default each row is one `evaluate` call. When the objective or the residual callback
    /// accepts row batches, the rows that need callbacks are evaluated channel by channel instead:
    /// all objective rows, then all constraint rows, or the reverse order under
    /// `InfeasibleObjectiveEvaluation::Skip`. A row-batch callback receives its channel in one call.
    /// A row equal to a stored or an earlier row reuses that candidate without a callback, as on
    /// the row-by-row path. The new candidates then update the incumbents in row order.
    fn evaluate_rows(
        &mut self,
        problem: &mut PopulationProblem<'_, '_>,
        domain: &IntegerDomain,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<FeasiblePopulationCandidate>> {
        let row_batches = problem.objective.accepts_row_batches()
            || problem
                .constraints
                .as_ref()
                .is_some_and(|constraints| constraints.accepts_row_batches());
        if !row_batches {
            return points
                .rows()
                .into_iter()
                .map(|row| self.evaluate(problem, domain, row.to_owned()))
                .collect();
        }
        let (sources, fresh) = plan_batch_rows(self.observations.as_ref(), points);
        if fresh.len() > self.reserved_rows {
            return input_error("internal domain-solver reservation exceeded a callback cap");
        }
        let domain_feasible: Vec<bool> = fresh
            .iter()
            .map(|&row| domain.contains(points.row(row), problem.bounds))
            .collect();
        if !self.allow_outside && domain_feasible.contains(&false) {
            return Err(DesignOptError::Numerical(
                "a projected proposal failed domain verification".into(),
            ));
        }
        let constraints_first =
            self.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip;
        let objective = &mut *problem.objective;
        let (scalars, residuals) = evaluate_channels(
            points.select(Axis(0), &fresh).view(),
            problem.constraints.as_deref_mut(),
            constraints_first,
            self.reservation
                .as_mut()
                .expect("paired operation was reserved"),
            |rows, reservation| Ok(objective_channel(objective, rows, reservation)?.to_vec()),
        )?;
        self.reserved_rows -= fresh.len();
        self.counts = self.ledger.counts();
        let has_constraints = problem.constraints.is_some();
        let mut built = Vec::with_capacity(fresh.len());
        for (((&row, feasible), scalar), residuals) in fresh
            .iter()
            .zip(domain_feasible)
            .zip(scalars)
            .zip(residuals)
        {
            let point = points.row(row).to_owned();
            let key = self
                .observations
                .as_ref()
                .map(|_| owned_design_key(point.view()));
            built.push(self.record_candidate(
                point,
                feasible,
                scalar,
                residuals,
                has_constraints,
                key,
            )?);
        }
        Ok(assemble_batch_rows(
            sources,
            built,
            self.observations.as_ref(),
            &mut self.reused,
        ))
    }

    /// Classify one new objective value and residual set, store it, and update the incumbents.
    ///
    /// `residuals` holds the residual record, its physical feasibility, and its violation, and
    /// `has_constraints` is true when the problem declares a residual callback.
    /// A nonfinite value that the policy does not accept is an evaluation error. Under
    /// `reuse_equal_designs`, `key` stores the candidate for later equal designs.
    ///
    /// The merit follows `feasibility.evaluation`. Without a merit term it is the admitted
    /// objective value, positive infinity when a residual rejects the design, and None without an
    /// objective value. With a term, `merit_record` computes it from `[objective_value]` and the
    /// residuals (`None` without a residual callback); a `+inf` objective or a rejecting residual
    /// gives `+inf` there too. Under `retain_evaluations`, the same call keeps its record, with the
    /// policies run also at `penalty_constant == 0`, as the candidate's `evaluation`. The formula
    /// runs only for a term or a record, so a default run copies nothing and stays bit-identical.
    /// A policy error of `merit_record` is an `Evaluation` error.
    fn record_candidate(
        &mut self,
        point: Array1<f64>,
        domain_feasible: bool,
        scalar: Option<f64>,
        residuals: CheckedResiduals,
        has_constraints: bool,
        key: Option<Vec<u64>>,
    ) -> Result<FeasiblePopulationCandidate> {
        let (residuals, physical, violation) = residuals;
        let objective_value = match scalar {
            None => None,
            Some(scalar) if scalar.is_finite() => Some(scalar),
            Some(scalar) => {
                if self.options.invalid_objective != InvalidObjectivePolicy::Reject
                    && !(self.options.invalid_objective == InvalidObjectivePolicy::PositiveInfinity
                        && scalar == f64::INFINITY)
                {
                    return Err(DesignOptError::Evaluation(
                        "objective must be finite or an explicitly accepted positive-infinite merit"
                            .into(),
                    ));
                }
                self.invalid += 1;
                (scalar == f64::INFINITY
                    && self.options.invalid_objective == InvalidObjectivePolicy::PositiveInfinity)
                    .then_some(scalar)
            }
        };
        let retain = self.feasibility.retain_evaluations;
        let (merit, evaluation) = match objective_value {
            Some(value) if self.merit_terms || retain => {
                let record = merit_record(
                    point.view(),
                    Array1::from_elem(1, value).view(),
                    has_constraints.then_some(&residuals),
                    &self.feasibility.evaluation,
                    retain,
                )?;
                (Some(record.objective), retain.then_some(record))
            }
            // A rejecting residual has infinite violation. Its merit is positive infinity, so a
            // finite objective cannot carry a rejected design to the top of a scalar-merit ranking.
            _ if violation == f64::INFINITY => (objective_value.map(|_| f64::INFINITY), None),
            _ => (objective_value, None),
        };
        let candidate = FeasiblePopulationCandidate {
            point,
            objective_value,
            merit,
            objective_skipped: scalar.is_none(),
            domain_feasible,
            physically_feasible: domain_feasible && physical,
            raw_violation: residuals.violation(),
            residuals,
            violation,
            evaluation,
        };
        if let Some((observations, key)) = self.observations.as_mut().zip(key) {
            observations.insert(key, candidate.clone());
        }
        if candidate.physically_feasible
            && candidate.objective_value.is_some_and(f64::is_finite)
            && self
                .best_feasible
                .as_ref()
                .is_none_or(|old| better(candidate.objective_value, old.objective_value))
        {
            self.best_feasible = Some(candidate.clone());
        }
        if self
            .best_violation
            .as_ref()
            .is_none_or(|old| violation_better(&candidate, old))
        {
            self.best_violation = Some(candidate.clone());
        }
        if !candidate.physically_feasible
            && self
                .best_infeasible
                .as_ref()
                .is_none_or(|old| violation_better(&candidate, old))
        {
            self.best_infeasible = Some(candidate.clone());
        }
        if candidate.objective_value.is_some_and(f64::is_finite)
            && self
                .best_objective
                .as_ref()
                .is_none_or(|old| better(candidate.objective_value, old.objective_value))
        {
            self.best_objective = Some(candidate.clone());
        }
        // The first observation starts the merit incumbent; ties keep the earlier observation.
        if self
            .best_merit
            .as_ref()
            .is_none_or(|old| better(candidate.merit, old.merit))
        {
            self.best_merit = Some(candidate.clone());
        }
        Ok(candidate)
    }

    /// Notify progress and optionally retain the completed population's original-model evidence.
    fn record(
        &mut self,
        iteration: usize,
        state: &[FeasiblePopulationCandidate],
        details: Option<PopulationDetails>,
        progress: &mut Option<&mut FeasiblePopulationProgressCallback<'_>>,
    ) -> bool {
        self.record_rows(iteration, state, state, details, progress)
    }

    /// Record a completed iteration as `record` does, with a separate population snapshot.
    ///
    /// Inputs: `state`, the rows that the spread and physical checks of the record read, and
    /// `rows`, the rows that the record keeps when `history.populations` is true. Direct sampling
    /// passes all evaluated rows as `state` and the rows of the last batch as `rows`.
    /// Output: the stop request of the progress callback.
    fn record_rows(
        &mut self,
        iteration: usize,
        state: &[FeasiblePopulationCandidate],
        rows: &[FeasiblePopulationCandidate],
        details: Option<PopulationDetails>,
        progress: &mut Option<&mut FeasiblePopulationProgressCallback<'_>>,
    ) -> bool {
        self.counts = self.ledger.counts();
        self.completed = iteration;
        if !self.options.history.retain && progress.is_none() {
            return false;
        }
        let (spread, physical) = physical_population_checks(
            state,
            spread_tolerance(self.options),
            self.feasibility.constraint_selection,
        );
        let record = FeasiblePopulationIteration {
            iteration,
            best_feasible: self.best_feasible.clone(),
            best_violation: self.best_violation.clone(),
            best_infeasible: self.best_infeasible.clone(),
            best_objective: self.best_objective.clone(),
            best_merit: self.best_merit.clone(),
            evaluation: physical_incumbent(self).and_then(|x| x.evaluation.clone()),
            counts: self.ledger.counts(),
            invalid_objectives: self.invalid,
            population_spread_satisfied: spread,
            all_physical_feasible: physical,
            population: self.options.history.populations.then(|| rows.to_vec()),
            details,
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
        };
        let stop = progress.as_mut().is_some_and(|callback| callback(&record));
        self.counts = self.ledger.counts();
        if self.options.history.retain {
            retain_record(&mut self.history, record, &self.options.history, |x| {
                x.iteration
            });
        }
        stop
    }

    /// Return the incumbent of the selection mode, retaining independent physical and spread
    /// qualification.
    ///
    /// Under `FeasibleFirst` the returned point is the best feasible observation, else the
    /// lowest-violation observation, and a convergence stop qualifies only when every final member
    /// is physically feasible. Under `ScalarMerit` the returned point is the lowest-merit
    /// observation, and a convergence stop qualifies without a member condition, because that mode
    /// has no feasibility gate. In both modes, `success` also needs a physically feasible returned
    /// point with a finite original objective.
    fn finish(
        self,
        problem: &PopulationProblem<'_, '_>,
        initial: Vec<FeasiblePopulationCandidate>,
        state: Vec<FeasiblePopulationCandidate>,
        status: FeasiblePopulationStop,
    ) -> FeasiblePopulationResult {
        let selection = self.feasibility.constraint_selection;
        let selected = physical_incumbent(&self);
        let point = selected.map(|x| x.point.clone()).or_else(|| {
            self.initial_plan
                .as_ref()
                .and_then(|rows| (rows.nrows() > 0).then(|| rows.row(0).to_owned()))
        });
        let objective_value = selected.and_then(|x| x.objective_value);
        let final_evaluation = selected.and_then(|x| x.evaluation.clone());
        let feasible = selected.is_some_and(|x| x.physically_feasible);
        let qualification_available = !initial.is_empty() || !state.is_empty();
        // The verdict also reads the domain, so its bound and integer excess enters. It is zero
        // for every design inside the domain; only an explicit sweep row can lie outside it.
        let constraint_violation = selected.filter(|_| qualification_available).map(|x| {
            x.raw_violation.max(domain_excess(
                x.point.view(),
                problem.bounds,
                &problem.integer_variables,
            ))
        });
        let (spread, physical) =
            physical_population_checks(&state, spread_tolerance(self.options), selection);
        // Under scalar-merit no member condition gates a convergence stop.
        let members_qualify = physical || selection == ConstraintSelection::ScalarMerit;
        let qualified = match status {
            FeasiblePopulationStop::PopulationSpread => spread && members_qualify,
            FeasiblePopulationStop::BestObjectiveChange
            | FeasiblePopulationStop::SamplingSpread
            | FeasiblePopulationStop::CustomConvergence => members_qualify,
            FeasiblePopulationStop::FixedDomain | FeasiblePopulationStop::ObjectiveThreshold => {
                true
            }
            _ => false,
        };
        let solver_status = status;
        let denied = self.ledger.exhausted();
        let status = if denied {
            FeasiblePopulationStop::MaxTotalEvaluations
        } else {
            status
        };
        FeasiblePopulationResult {
            solver_status,
            qualification_available,
            constraint_violation,
            planned_initial_population: self
                .options
                .retain_populations
                .then_some(self.initial_plan)
                .flatten(),
            point,
            objective_value,
            feasible,
            success: !denied
                && qualified
                && feasible
                && objective_value.is_some_and(f64::is_finite),
            status,
            best_feasible: self.best_feasible,
            best_violation: self.best_violation,
            best_infeasible: self.best_infeasible,
            best_objective: self.best_objective,
            best_merit: self.best_merit,
            final_evaluation,
            counts: self.ledger.counts(),
            invalid_objectives: self.invalid,
            reused_evaluations: self.reused,
            n_iterations: self.completed,
            population_spread_satisfied: spread,
            all_physical_feasible: physical,
            bounds: problem.bounds.clone(),
            integer_variables: problem.integer_variables.clone(),
            constraint_tolerances: problem.constraints.as_ref().map(|x| x.tolerances.clone()),
            integer_projection: self.feasibility.integer_projection,
            outside_points: self.outside_points,
            initial_population: self.options.retain_populations.then_some(initial),
            final_population: self.options.retain_populations.then_some(state),
            history: self.history.into(),
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
            initial_rng_state: self.initial_rng_state,
        }
    }
}

/// Return the largest residual excess beyond each declared tolerance, or zero without an excess.
///
/// Inputs are residuals with their matching tolerance vectors. The output is nonnegative and can be
/// positive infinity for an explicitly rejecting residual. One residual therefore does not need to
/// balance another, and the result needs no weight between residual units.
fn physical_violation(residuals: &ConstraintResiduals, tolerances: &ConstraintTolerances) -> f64 {
    residuals
        .inequality
        .iter()
        .zip(&tolerances.inequality)
        .map(|(c, t)| (c - t).max(0.0))
        .chain(
            residuals
                .equality
                .iter()
                .zip(&tolerances.equality)
                .map(|(h, t)| (h.abs() - t).max(0.0)),
        )
        .fold(0.0, f64::max)
}

/// Return the largest raw bound and integer excess of a design, in design units.
///
/// The bound excess of a coordinate is `max(lower - x, x - upper, 0)`. A declared integer
/// coordinate adds `|x - round(x)|`. Input: a finite design of the box dimension. Output: a
/// nonnegative value, exactly zero for a design inside the box and on the integer lattice.
fn domain_excess(point: ArrayView1<'_, f64>, bounds: &DesignBox, integers: &[usize]) -> f64 {
    let bound = point
        .iter()
        .zip(bounds.lower().iter().zip(bounds.upper()))
        .map(|(&x, (&lower, &upper))| (lower - x).max(x - upper).max(0.0))
        .fold(0.0, f64::max);
    integers
        .iter()
        .map(|&index| (point[index] - point[index].round()).abs())
        .fold(bound, f64::max)
}

/// Hold one residual record, its physical feasibility, and its violation beyond the tolerances.
type CheckedResiduals = (ConstraintResiduals, bool, f64);

/// Name where one row of a domain batch takes its candidate on the row-batch path.
enum BatchRow {
    /// The stored candidate with this design key.
    Stored(Vec<u64>),
    /// The candidate of an earlier equal row of this batch, at this position among the new rows.
    Repeat(usize),
    /// A new candidate, at this position among the new rows.
    New(usize),
}

/// Find the rows of a domain batch that need callbacks, as the row-by-row path finds them.
///
/// Without a store (`reuse_equal_designs` off), every row is new. With a store, a row equal to a
/// stored design or to an earlier row of the batch reuses that candidate. Return the source of each
/// row and the indices of the new rows, both in row order.
fn plan_batch_rows<C>(
    observations: Option<&HashMap<Vec<u64>, C>>,
    points: ArrayView2<'_, f64>,
) -> (Vec<BatchRow>, Vec<usize>) {
    let mut sources = Vec::with_capacity(points.nrows());
    let mut fresh = Vec::new();
    let mut first = HashMap::new();
    for (row, point) in points.rows().into_iter().enumerate() {
        if let Some(observations) = observations {
            let key = owned_design_key(point);
            if observations.contains_key(&key) {
                sources.push(BatchRow::Stored(key));
                continue;
            }
            if let Some(&position) = first.get(&key) {
                sources.push(BatchRow::Repeat(position));
                continue;
            }
            first.insert(key, fresh.len());
        }
        sources.push(BatchRow::New(fresh.len()));
        fresh.push(row);
    }
    (sources, fresh)
}

/// Return one candidate per batch row from the new candidates and the store.
/// Add one to `reused` for each row that reuses a candidate without a callback.
fn assemble_batch_rows<C: Clone>(
    sources: Vec<BatchRow>,
    built: Vec<C>,
    observations: Option<&HashMap<Vec<u64>, C>>,
    reused: &mut usize,
) -> Vec<C> {
    sources
        .into_iter()
        .map(|source| match source {
            BatchRow::New(position) => built[position].clone(),
            BatchRow::Repeat(position) => {
                *reused += 1;
                built[position].clone()
            }
            BatchRow::Stored(key) => {
                *reused += 1;
                observations
                    .and_then(|observations| observations.get(&key))
                    .expect("planned rows reuse stored candidates")
                    .clone()
            }
        })
        .collect()
}

/// Evaluate the new rows of one domain batch channel by channel, in the selected order.
///
/// Objective first: every row gets an objective output, then every row gets residuals.
/// Constraints first: every row gets residuals, then only the physically feasible rows get an
/// objective output. `objective` evaluates one channel of rows under the reservation.
/// Return one optional objective output and one `(residuals, feasible, violation)` triple per row,
/// in row order. Without constraints, each residual record is empty and feasible.
fn evaluate_channels<T>(
    points: ArrayView2<'_, f64>,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    constraints_first: bool,
    reservation: &mut EvaluationReservation,
    mut objective: impl FnMut(ArrayView2<'_, f64>, &mut EvaluationReservation) -> Result<Vec<T>>,
) -> Result<(Vec<Option<T>>, Vec<CheckedResiduals>)> {
    let count = points.nrows();
    let mut outputs: Vec<Option<T>> = (0..count).map(|_| None).collect();
    if count == 0 {
        return Ok((outputs, Vec::new()));
    }
    if !constraints_first {
        outputs = objective(points, reservation)?
            .into_iter()
            .map(Some)
            .collect();
    }
    let residuals = match constraints {
        Some(constraints) => {
            let records = constraints.evaluate_channel(points, reservation)?;
            records
                .into_iter()
                .map(|residuals| {
                    let feasible = residuals.feasible(&constraints.tolerances)?;
                    let violation = physical_violation(&residuals, &constraints.tolerances);
                    Ok((residuals, feasible, violation))
                })
                .collect::<Result<Vec<_>>>()?
        }
        None => (0..count)
            .map(|_| {
                Ok((
                    ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))?,
                    true,
                    0.0,
                ))
            })
            .collect::<Result<Vec<_>>>()?,
    };
    if constraints_first {
        // The objective of a design that violates a residual is not needed.
        let feasible: Vec<usize> = (0..count).filter(|&row| residuals[row].1).collect();
        if !feasible.is_empty() {
            let values = objective(points.select(Axis(0), &feasible).view(), reservation)?;
            for (&row, value) in feasible.iter().zip(values) {
                outputs[row] = Some(value);
            }
        }
    }
    Ok((outputs, residuals))
}

/// Invoke the vector objective at every row of an admitted reservation, in the form it selects.
///
/// A vector objective that accepts row batches receives a nonempty matrix in one call, which is one
/// callback batch. Otherwise each row is one call and one batch. Return one unchecked vector per row.
fn multiobjective_channel(
    objective: &mut dyn MultiObjective,
    points: ArrayView2<'_, f64>,
    reservation: &mut EvaluationReservation,
) -> Result<Vec<Array1<f64>>> {
    if objective.accepts_row_batches() && points.nrows() > 0 {
        reservation.begin_objective(points.nrows())?;
        let values = objective.evaluate_rows(points)?;
        if values.nrows() != points.nrows() {
            return Err(DesignOptError::Evaluation(
                "row-batch Pareto objective must return one row per design row".into(),
            ));
        }
        return Ok(values
            .rows()
            .into_iter()
            .map(|row| row.to_owned())
            .collect());
    }
    points
        .rows()
        .into_iter()
        .map(|point| {
            reservation.begin_objective(1)?;
            objective.evaluate(point)
        })
        .collect()
}

/// Prefer lower physical violation, then a lower finite scalar on an exact tie.
fn violation_better(
    candidate: &FeasiblePopulationCandidate,
    previous: &FeasiblePopulationCandidate,
) -> bool {
    let order = candidate.violation.total_cmp(&previous.violation);
    order == std::cmp::Ordering::Less
        || (order == std::cmp::Ordering::Equal
            && better(candidate.objective_value, previous.objective_value))
}

/// Return true when `candidate` ranks strictly before `previous` under the selection mode.
///
/// `FeasibleFirst` (Deb's rules): a physically feasible design ranks before an infeasible one.
/// Two feasible designs compare original objectives. Two infeasible designs compare the largest
/// tolerance-adjusted excess, then the original objectives on an exact tie.
/// `ScalarMerit`: a strictly lower merit ranks first. In both modes a finite value ranks before
/// positive infinity, any value ranks before None, and equal values do not rank before each other.
fn candidate_better(
    candidate: &FeasiblePopulationCandidate,
    previous: &FeasiblePopulationCandidate,
    selection: ConstraintSelection,
) -> bool {
    if selection == ConstraintSelection::ScalarMerit {
        return better(candidate.merit, previous.merit);
    }
    match (candidate.physically_feasible, previous.physically_feasible) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => better(candidate.objective_value, previous.objective_value),
        (false, false) => violation_better(candidate, previous),
    }
}

/// Return the scalar that the selection mode ranks: the original objective under `FeasibleFirst`,
/// the merit under `ScalarMerit`. None marks an unavailable value.
fn ranked_value(
    candidate: &FeasiblePopulationCandidate,
    selection: ConstraintSelection,
) -> Option<f64> {
    match selection {
        ConstraintSelection::FeasibleFirst => candidate.objective_value,
        ConstraintSelection::ScalarMerit => candidate.merit,
    }
}

/// Check finite agreement of the ranked values and original physical feasibility independently.
///
/// Inputs: observed rows, an optional nonnegative absolute range tolerance (None disables the
/// spread test; the run records pass `spread_tolerance`, the tolerance of the stop test), and the
/// selection mode, which picks the ranked value (`ranked_value`).
/// Output: (every ranked value is finite and their range is within the tolerance, every row is
/// physically feasible). An empty population fails both tests.
fn physical_population_checks(
    state: &[FeasiblePopulationCandidate],
    tolerance: Option<f64>,
    selection: ConstraintSelection,
) -> (bool, bool) {
    let values: Vec<Option<f64>> = state.iter().map(|x| ranked_value(x, selection)).collect();
    (
        scalar_spread(&values, tolerance),
        all_physically_feasible(state),
    )
}

/// Return true when the population is nonempty and every row is physically feasible.
fn all_physically_feasible(state: &[FeasiblePopulationCandidate]) -> bool {
    !state.is_empty() && state.iter().all(|x| x.physically_feasible)
}

/// Return whether a passed convergence test may stop the current population.
///
/// This is the one feasibility gate of every domain convergence test: the default spread and
/// singleton tests, the CMA-ES sampling-spread test, and a custom convergence callback.
/// Under `FeasibleFirst` the gate opens when every current member is physically feasible, or when
/// `infeasible_spread` is `StopWithEvidence`. Under `ScalarMerit` it is always open.
///
/// Theory: agreement among infeasible designs, or any other verdict about them, says nothing about
/// the constrained problem. The gate reserves the convergence stop for a population whose every
/// member satisfies the constraints. For a projected row, `physically_feasible` is true exactly when
/// every residual is inside its tolerance. A passed gate does not certify optimality.
fn convergence_gate(
    state: &[FeasiblePopulationCandidate],
    feasibility: &PopulationFeasibilityOptions,
) -> bool {
    match feasibility.constraint_selection {
        ConstraintSelection::ScalarMerit => true,
        ConstraintSelection::FeasibleFirst => {
            all_physically_feasible(state)
                || feasibility.infeasible_spread == InfeasibleSpreadPolicy::StopWithEvidence
        }
    }
}

/// Reject feasibility options that a domain route cannot apply, before any draw or callback.
///
/// Inputs: the options and `population_method`, true for differential evolution, particle swarm,
/// the genetic algorithm, and CMA-ES, and false for direct sampling and Pareto search.
/// The checks run in this order, and each one returns `InvalidInput`:
///
/// 1. `feasibility.evaluation.validate()`, with the messages of the merit policy.
/// 2. Direct sampling and Pareto search rank feasible first only. They reject `ScalarMerit`, and
///    then any merit term or a scalarizer of `evaluation`, which they would not read, and then
///    `retain_evaluations`, because they keep no decomposition records.
/// 3. The population methods reject a scalarizer, because the domain objective is already
///    scalar; then `FeasibleFirst` with a merit term, which feasible-first ranking would not
///    read; then `ScalarMerit` with `InfeasibleObjectiveEvaluation::Skip`, because scalar-merit
///    ranking reads every objective.
///
/// A merit term is a set penalty or barrier callback, or a nonzero penalty constant, multiplier,
/// or merit weight (`merit_term_names`). The term test needs no problem, so `FeasibleFirst`
/// rejects a term also for a problem without constraints, as DesignOptPy does.
/// `workflow::solve` runs the same check for every phase before any callback (`PointSolver::check`).
pub(crate) fn validate_feasibility_options(
    feasibility: &PopulationFeasibilityOptions,
    population_method: bool,
) -> Result<()> {
    let evaluation = &feasibility.evaluation;
    evaluation.validate()?;
    let terms = merit_term_names(evaluation);
    let scalar_merit = feasibility.constraint_selection == ConstraintSelection::ScalarMerit;
    if !population_method {
        if scalar_merit {
            return input_error(
                "constraint_selection scalar-merit is supported by differential evolution, particle swarm, the genetic algorithm, and CMA-ES",
            );
        }
        let names: Vec<&str> = evaluation
            .scalarizer
            .as_ref()
            .map(|_| "scalarizer")
            .into_iter()
            .chain(terms)
            .collect();
        if !names.is_empty() {
            return input_error(&format!(
                "direct sampling and Pareto search do not read {}; remove these terms",
                names.join(", ")
            ));
        }
        if feasibility.retain_evaluations {
            return input_error(
                "retain_evaluations is supported by differential evolution, particle swarm, the genetic algorithm, and CMA-ES",
            );
        }
        return Ok(());
    }
    if evaluation.scalarizer.is_some() {
        return input_error(
            "population merit policies take a scalar objective; remove the scalarizer",
        );
    }
    if !scalar_merit && !terms.is_empty() {
        return input_error(&format!(
            "constraint_selection feasible-first does not read {}; use scalar-merit or remove these terms",
            terms.join(", ")
        ));
    }
    if scalar_merit && feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
        return input_error(
            "infeasible_objective skip requires constraint_selection feasible-first",
        );
    }
    Ok(())
}

/// Return the names of the merit terms that a policy sets, in the order of DesignOptPy.
///
/// Input: a merit policy. Output: `inequality_penalty`, `equality_penalty`, and
/// `inequality_barrier` when the callback is set, then `penalty_constant`, `inequality_lagrange`,
/// `equality_lagrange`, `inequality_merit_weight`, and `equality_merit_weight` when any value is
/// nonzero. An empty list means that the merit equals the objective, apart from `+inf` for a
/// rejected design. For a validated policy, a nonzero penalty constant is a positive one.
pub(crate) fn merit_term_names(evaluation: &EvaluationOptions) -> Vec<&'static str> {
    let callbacks = [
        (
            "inequality_penalty",
            evaluation.inequality_penalty.is_some(),
        ),
        ("equality_penalty", evaluation.equality_penalty.is_some()),
        (
            "inequality_barrier",
            evaluation.inequality_barrier.is_some(),
        ),
    ];
    let numbers = [
        ("penalty_constant", evaluation.penalty_constant != 0.0),
        (
            "inequality_lagrange",
            evaluation.inequality_lagrange.iter().any(|v| *v != 0.0),
        ),
        (
            "equality_lagrange",
            evaluation.equality_lagrange.iter().any(|v| *v != 0.0),
        ),
        (
            "inequality_merit_weight",
            evaluation.inequality_merit_weight.iter().any(|v| *v != 0.0),
        ),
        (
            "equality_merit_weight",
            evaluation.equality_merit_weight.iter().any(|v| *v != 0.0),
        ),
    ];
    callbacks
        .into_iter()
        .chain(numbers)
        .filter_map(|(name, set)| set.then_some(name))
        .collect()
}

/// Read current and previous original-model observations without changing solver state.
/// All arrays are borrowed immutably. Missing previous evidence is represented by None.
pub struct PopulationConvergenceState<'a> {
    /// One-based completed generation.
    pub iteration: usize,
    /// Current fully evaluated population.
    pub population: &'a [FeasiblePopulationCandidate],
    /// Population before this generation, when available.
    pub population_previous: Option<&'a [FeasiblePopulationCandidate]>,
    /// Current global incumbent of the selection mode. Under `FeasibleFirst`: the best feasible
    /// observation, else the lowest-violation observation. Under `ScalarMerit`: the lowest-merit
    /// observation (`best_merit`).
    pub optimum: Option<&'a FeasiblePopulationCandidate>,
    /// Global incumbent before this generation, when available.
    pub optimum_previous: Option<&'a FeasiblePopulationCandidate>,
    /// Actual independent objective and residual callback counts.
    pub counts: EvaluationCounts,
}

/// Produce exactly count finite design rows. Solvers project returned rows before model calls.
/// The callback receives the finite box and the run's explicit random generator.
/// Initialization calls it once with the missing row count, and never with zero rows. Lazy direct
/// sampling (`BruteForceOptions::lazy_sampling`) calls it once per batch that needs generated rows,
/// with that batch's positive missing count.
pub type PopulationSamplingCallback<'a> =
    dyn FnMut(&DesignBox, usize, &mut dyn RngCore) -> Result<Array2<f64>> + 'a;

/// Return a convergence decision from immutable generation evidence. Errors propagate unchanged.
///
/// Under `ConstraintSelection::FeasibleFirst`, a true decision stops the run only while every
/// current member is physically feasible, unless `infeasible_spread` is `StopWithEvidence`.
/// Under `ScalarMerit`, a true decision stops the run without a feasibility gate.
/// The callback runs after every completed generation, so a stateful callback sees each one.
/// A decision does not replace the final qualification of the returned point.
/// Theory: agreement among infeasible designs, or any other verdict about them, says nothing about
/// the constrained problem, so the gate reserves the convergence stop for a feasible population.
pub type PopulationConvergenceCallback<'a> =
    dyn FnMut(&PopulationConvergenceState<'_>) -> Result<bool> + 'a;

/// Replace initialization or convergence through optional native callbacks.
/// Captured closure state supplies callback options. No thread-safety bound is required.
#[derive(Default)]
pub struct PopulationCallbacks<'a> {
    /// Sample only missing initial rows. None uses the method's named sampling strategy.
    /// Lazy direct sampling calls it once per batch that needs generated rows instead.
    pub sampling: Option<&'a mut PopulationSamplingCallback<'a>>,
    /// Replace the default convergence criterion after each completed generation.
    ///
    /// Under `FeasibleFirst`, a true decision stops the run only while every current member is
    /// physically feasible, unless `infeasible_spread` is `StopWithEvidence`; otherwise the run
    /// continues to another stop. Under `ScalarMerit` no feasibility gate applies. The callback runs
    /// after every generation, also while the gate is closed. A decision does not replace the final
    /// qualification. Agreement among infeasible designs says nothing about the constrained problem,
    /// so the gate reserves the stop for a feasible population; a passed gate does not certify
    /// optimality. Under `InfeasibleObjectiveEvaluation::Skip` a skipped member is physically
    /// infeasible, so the gate stays closed, but the callback still runs in every generation;
    /// DesignOptPy makes no call then, so the stop verdict agrees and only the call count differs.
    pub convergence: Option<&'a mut PopulationConvergenceCallback<'a>>,
    /// Sample initial physical velocities for particle swarm only. Other methods reject this hook.
    pub velocity_sampling: Option<&'a mut PopulationSamplingCallback<'a>>,
}

/// Check finite current-population objective agreement against a nonnegative finite tolerance.
/// Return false for empty or invalid observations. This test does not prove optimality.
/// It reads the original objectives (`objective_value`) in both selection modes.
pub fn population_objective_range(
    state: &PopulationConvergenceState<'_>,
    tolerance: f64,
) -> Result<bool> {
    nonnegative(tolerance, "population objective tolerance")?;
    Ok(physical_population_checks(
        state.population,
        Some(tolerance),
        ConstraintSelection::FeasibleFirst,
    )
    .0)
}

/// Check the change of two finite incumbent scalars against an absolute and a relative tolerance.
///
/// Inputs:
/// - `state`: the generation evidence. The predicate reads `objective_value` of `state.optimum` and
///   of `state.optimum_previous`.
/// - `tolerance`: finite nonnegative absolute allowance on the change, in objective units.
/// - `relative_tolerance`: finite nonnegative allowance relative to the larger of the two
///   incumbent magnitudes. Zero keeps the absolute rule.
///
/// Output: `Ok(true)` when `|f - f_prev| <= tolerance + relative_tolerance * max(|f|, |f_prev|)`.
/// The rule is [`crate::gradient_methods::objective_change_within_tolerance`], which evaluates the
/// relative branch in a scaled form that stays finite near the `f64` limit. `Ok(false)` when either
/// incumbent or its objective value is unavailable, or when a value is NaN or infinite. Two equal
/// values, also two zeros, pass. With `tolerance = 0.0` and a positive `relative_tolerance`, a
/// positive rescaling of the objective does not change the decision. At `relative_tolerance = 0.0`
/// the decision is bit-identical to the plain absolute test `(f - f_prev).abs() <= tolerance`.
///
/// Errors: `InvalidInput` when either tolerance is negative, NaN, or infinite. Both checks run
/// before any observation check, so an invalid value fails in the first generation.
///
/// Use: the predicate is for `PopulationCallbacks::convergence` closures, which capture the two
/// tolerances. A stop through it is `CustomConvergence` and is subject to the feasibility gate of
/// that callback. The default convergence rule of the population methods (the population objective
/// spread, or the best-objective change of a one-member run, with
/// `PopulationOptions::convergence_tolerance`) stays absolute. Feasibility of the
/// returned design is checked by the solver. DesignOptPy has the same name; its keyword
/// `relative_tolerance` defaults to `0.0`.
pub fn best_objective_change(
    state: &PopulationConvergenceState<'_>,
    tolerance: f64,
    relative_tolerance: f64,
) -> Result<bool> {
    nonnegative(tolerance, "best objective tolerance")?;
    nonnegative(relative_tolerance, "best objective relative tolerance")?;
    let Some((next, old)) = state
        .optimum
        .and_then(|x| x.objective_value)
        .zip(state.optimum_previous.and_then(|x| x.objective_value))
    else {
        return Ok(false);
    };
    crate::gradient_methods::objective_change_within_tolerance(
        old,
        next,
        tolerance,
        relative_tolerance,
    )
}

/// Return the current incumbent of the selection mode without a new model evaluation.
/// `FeasibleFirst`: the best feasible observation, else the lowest-violation observation.
/// `ScalarMerit`: the lowest-merit observation.
fn physical_incumbent<'a>(
    run: &'a PhysicalPopulationRun<'_>,
) -> Option<&'a FeasiblePopulationCandidate> {
    match run.feasibility.constraint_selection {
        ConstraintSelection::FeasibleFirst => {
            run.best_feasible.as_ref().or(run.best_violation.as_ref())
        }
        ConstraintSelection::ScalarMerit => run.best_merit.as_ref(),
    }
}

/// Build finite physical point rows from aligned evaluated candidate records.
fn physical_points(state: &[FeasiblePopulationCandidate], dimension: usize) -> Array2<f64> {
    Array2::from_shape_fn((state.len(), dimension), |(i, j)| state[i].point[j])
}

/// Expose aligned points and optional original scalars in existing algorithm diagnostic records.
fn physical_scalar_population(
    state: &[FeasiblePopulationCandidate],
    dimension: usize,
) -> ScalarPopulation {
    ScalarPopulation {
        points: physical_points(state, dimension),
        objectives: state.iter().map(|x| x.objective_value).collect(),
    }
}

/// Return the stop of a fixed domain, where no generation can change the only design.
///
/// Inputs: the evaluated initial population and the selection mode. Output: `NoFiniteCandidate`
/// when no member has a finite ranked value (`ranked_value`: the original objective under
/// `FeasibleFirst`, the merit under `ScalarMerit`) and no member skipped its objective, else
/// `FixedDomain`. A merit term can give a physically feasible design the merit `+inf`, for
/// example a barrier at the constraint boundary. The ranking then has no finite candidate, so the
/// stop must not qualify the run, as in DesignOptPy. A skipped objective keeps `FixedDomain`;
/// the skip happens only at a physically infeasible design, so the run reports `Infeasible`.
fn fixed_domain_stop(
    state: &[FeasiblePopulationCandidate],
    selection: ConstraintSelection,
) -> FeasiblePopulationStop {
    let finite = state.iter().any(|row| {
        row.objective_skipped || ranked_value(row, selection).is_some_and(f64::is_finite)
    });
    if finite {
        FeasiblePopulationStop::FixedDomain
    } else {
        FeasiblePopulationStop::NoFiniteCandidate
    }
}

/// Fill and project initialization rows, then admit the complete paired batch before callbacks.
///
/// Output: the evaluated initial population and an optional stop: the budget stop of a denied
/// batch (with an empty population), or the stop of a fixed domain (`fixed_domain_stop`).
fn initialize_physical(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut impl Rng,
    domain: &IntegerDomain,
    run: &mut PhysicalPopulationRun<'_>,
    callbacks: &mut PopulationCallbacks<'_>,
) -> Result<(
    Vec<FeasiblePopulationCandidate>,
    Option<FeasiblePopulationStop>,
)> {
    let n = run.options.population_size;
    let d = problem.bounds.dimension();
    let supplied = initial.map_or(0, |x| x.nrows());
    let planned = if let Some(sampler) = callbacks.sampling.as_mut().filter(|_| supplied < n) {
        let sampled = sampler(problem.bounds, n - supplied, rng)?;
        if sampled.dim() != (n - supplied, d) || sampled.iter().any(|x| !x.is_finite()) {
            return input_error(
                "population sampler must return the requested finite design matrix",
            );
        }
        let mut planned = Array2::zeros((n, d));
        if let Some(rows) = initial {
            planned
                .slice_axis_mut(Axis(0), Slice::from(..supplied))
                .assign(&rows);
        }
        planned
            .slice_axis_mut(Axis(0), Slice::from(supplied..))
            .assign(&sampled);
        planned
    } else {
        initial_designs(problem.bounds, initial, n, run.options.sampling, rng)?
    };
    let mut projected = planned;
    for mut row in projected.rows_mut() {
        let point = domain.project(row.view(), problem.bounds)?;
        row.assign(&point);
    }
    run.initial_plan = Some(projected.clone());
    let mut state = Vec::with_capacity(n);
    // Reserve only the designs that need a call; equal designs reuse the first observation.
    let required = run
        .reuse_flags(projected.rows())
        .iter()
        .filter(|reused| !**reused)
        .count();
    if let Some(stop) = run.reserve_batch(required, problem.constraints.is_some()) {
        return Ok((state, Some(stop)));
    }
    // The initial rows are independent, so they form one callback batch per channel.
    state.extend(run.evaluate_rows(problem, domain, projected.view())?);
    // A fixed domain stops with its own reason (`fixed_domain_stop`); otherwise the objective
    // threshold is tested on the initial population (`PopulationOptions::objective_threshold`).
    let stop = if domain.is_fixed(problem.bounds) {
        Some(fixed_domain_stop(
            &state,
            run.feasibility.constraint_selection,
        ))
    } else if run.threshold_reached() {
        Some(FeasiblePopulationStop::ObjectiveThreshold)
    } else {
        None
    };
    Ok((state, stop))
}

/// Apply the declared convergence callback or the default test, then the one feasibility gate.
///
/// Inputs: the run, the current population, the population before this generation, the incumbent
/// before this generation, the one-based generation, and the callbacks. `previous` is read only by
/// a custom convergence callback, so a solver may pass None when `callbacks.convergence` is None.
/// Output: `CustomConvergence`, `PopulationSpread`, or `BestObjectiveChange` (one member) when the
/// test passed and `convergence_gate` is open, otherwise None.
///
/// The custom callback runs in every generation, before the gate, so a stateful callback sees each
/// generation. The default test reads the ranked values of the selection mode: the range of the
/// current values, or for one member the change of the incumbent value. Under `FeasibleFirst` the
/// gate opens only for a physically feasible population (or `StopWithEvidence`); under
/// `ScalarMerit` it is always open. Physical qualification of the returned point stays in `finish`.
fn physical_convergence(
    run: &PhysicalPopulationRun<'_>,
    state: &[FeasiblePopulationCandidate],
    previous: Option<&[FeasiblePopulationCandidate]>,
    previous_best: Option<&FeasiblePopulationCandidate>,
    iteration: usize,
    callbacks: &mut PopulationCallbacks<'_>,
) -> Result<Option<FeasiblePopulationStop>> {
    let gate = convergence_gate(state, run.feasibility);
    if let Some(callback) = callbacks.convergence.as_mut() {
        let converged = callback(&PopulationConvergenceState {
            iteration,
            population: state,
            population_previous: previous,
            optimum: physical_incumbent(run),
            optimum_previous: previous_best,
            counts: run.counts,
        })?;
        return Ok((converged && gate).then_some(FeasiblePopulationStop::CustomConvergence));
    }
    let selection = run.feasibility.constraint_selection;
    let values: Vec<_> = state
        .iter()
        .map(|row| ranked_value(row, selection))
        .collect();
    let spread = default_population_converged(
        &values,
        previous_best.and_then(|row| ranked_value(row, selection)),
        physical_incumbent(run).and_then(|row| ranked_value(row, selection)),
        run.options,
    );
    Ok((spread && gate).then_some(if state.len() == 1 {
        FeasiblePopulationStop::BestObjectiveChange
    } else {
        FeasiblePopulationStop::PopulationSpread
    }))
}

/// Minimize a scalar over a mixed domain with swarm memories ranked by the constraint selection.
/// Inputs match the original swarm options, with PopulationProblem and explicit domain policies.
/// Return original observations, separate hard callback counts, stop reason, and optional diagnostics.
/// Project moved positions before both callbacks. Store actual projected displacement as velocity.
/// Under `FeasibleFirst` (default), personal and global memories prefer physical feasibility first.
/// Under `ScalarMerit`, a personal memory takes a strictly lower merit, and the global memory is
/// the lowest-merit observation.
pub fn particle_swarm_with_domain(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParticleSwarmOptions,
    feasibility: &PopulationFeasibilityOptions,
    progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    particle_swarm_with_callbacks(
        problem,
        initial,
        rng,
        options,
        feasibility,
        &mut PopulationCallbacks::default(),
        progress,
    )
}

/// Run mixed-domain particle motion with optional native initialization and convergence callbacks.
/// Callbacks receive the explicit generator or immutable original-model evidence. Errors propagate.
/// All other inputs and outputs follow particle_swarm_with_domain. Complete moved swarms fit both caps.
#[allow(clippy::too_many_arguments)]
pub fn particle_swarm_with_callbacks(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParticleSwarmOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    validate_feasibility_options(feasibility, true)?;
    validate_population(problem.bounds, initial, &options.population, 1)?;
    nonnegative(options.inertia, "inertia")?;
    nonnegative(options.cognitive, "cognitive")?;
    nonnegative(options.social, "social")?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let bounds = problem.bounds;
    let d = bounds.dimension();
    let n = options.population.population_size;
    let (mut lower, mut upper) = velocity_limits(&options.velocity_bounds, bounds)?;
    for column in 0..d {
        if bounds.lower()[column] == bounds.upper()[column]
            || domain
                .intervals
                .iter()
                .any(|&(i, a, b)| i == column && a == b)
        {
            lower[column] = 0.0;
            upper[column] = 0.0;
        }
    }
    let mut run = PhysicalPopulationRun::new(&options.population, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);
    let (mut state, stop) =
        initialize_physical(problem, initial, rng, &domain, &mut run, callbacks)?;
    let initial_state = state.clone();
    if let Some(status) = stop {
        return Ok(run.finish(problem, initial_state, state, status));
    }
    let mut personal = state.clone();
    let mut velocities = initialize_swarm_velocities(
        &lower,
        &upper,
        n,
        options.population.max_iterations,
        rng,
        &mut callbacks.velocity_sampling,
    )?;
    let mut status = FeasiblePopulationStop::MaxIterations;
    for iteration in 1..=options.population.max_iterations {
        if let Some(stop) = run.reserve_batch(n, problem.constraints.is_some()) {
            status = stop;
            break;
        }
        // Only a custom convergence callback reads the previous population.
        let previous = callbacks.convergence.is_some().then(|| state.clone());
        let previous_best = physical_incumbent(&run).cloned();
        let starting = physical_points(&state, d);
        let starting_personal = physical_points(&personal, d);
        let starting_global = previous_best.as_ref().map(|x| x.point.clone());
        let mut moved = starting.clone();
        let mut displacement = Array2::zeros((n, d));
        let mut finite = true;
        for row in 0..n {
            for column in 0..d {
                let c = draw_swarm_weight(options.cognitive, options.coefficients, rng);
                let s = draw_swarm_weight(options.social, options.coefficients, rng);
                let velocity = options.inertia * velocities[(row, column)]
                    + c * (personal[row].point[column] - starting[(row, column)])
                    + starting_global
                        .as_ref()
                        .map_or(0.0, |x| s * (x[column] - starting[(row, column)]));
                if velocity.is_nan() {
                    finite = false;
                    break;
                }
                velocities[(row, column)] = velocity.clamp(lower[column], upper[column]);
            }
            if !finite {
                break;
            }
            let proposal = Array1::from_shape_fn(d, |j| starting[(row, j)] + velocities[(row, j)]);
            for column in 0..d {
                if proposal[column] < bounds.lower()[column]
                    || proposal[column] > bounds.upper()[column]
                {
                    velocities[(row, column)] = 0.0;
                }
            }
            let projected = domain.project(proposal.view(), bounds)?;
            for column in 0..d {
                moved[(row, column)] = projected[column];
                displacement[(row, column)] = projected[column] - starting[(row, column)];
            }
        }
        if !finite {
            status = FeasiblePopulationStop::NumericalError;
            break;
        }
        let mut improved = vec![false; n];
        // The moved particles are independent, so they form one callback batch per channel.
        state = run.evaluate_rows(problem, &domain, moved.view())?;
        for (row, candidate) in state.iter().enumerate() {
            if candidate_better(candidate, &personal[row], feasibility.constraint_selection) {
                personal[row] = candidate.clone();
                improved[row] = true;
            }
        }
        let details = options.population.history.algorithm_details.then(|| {
            PopulationDetails::ParticleSwarm {
                starting_population: starting,
                velocities: displacement,
                starting_personal_best: starting_personal,
                starting_global_best: starting_global,
                personal_best: physical_scalar_population(&personal, d),
                improved,
            }
        });
        if run.record(iteration, &state, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        if run.threshold_reached() {
            status = FeasiblePopulationStop::ObjectiveThreshold;
            break;
        }
        if let Some(stop) = physical_convergence(
            &run,
            &state,
            previous.as_deref(),
            previous_best.as_ref(),
            iteration,
            callbacks,
        )? {
            status = stop;
            break;
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}

/// Convert the ranked scalar observations to one finite fitness per population member.
/// The input holds the original objectives under `ConstraintSelection::FeasibleFirst` and the
/// merits under `ScalarMerit`, as the DesignOptPy `fitness_function` receives them.
/// None marks an invalid scalar. Higher fitness is preferred by native selection.
pub type GeneticFitnessCallback<'a> = dyn FnMut(&[Option<f64>]) -> Result<Vec<f64>> + 'a;

/// Return in-range parent pairs from fitness and the explicit random generator.
/// The usize input is the native default pair count. A callback may return a different count.
pub type GeneticSelectionCallback<'a> =
    dyn FnMut(&[f64], usize, &mut dyn RngCore) -> Result<Vec<[usize; 2]>> + 'a;

/// Cross paired parent matrices using aligned fitness vectors and the explicit random generator.
/// Return two finite child matrices with the same shape as each parent matrix.
pub type GeneticCrossoverCallback<'a> = dyn FnMut(
        ArrayView2<'_, f64>,
        ArrayView2<'_, f64>,
        &[f64],
        &[f64],
        &mut dyn RngCore,
    ) -> Result<(Array2<f64>, Array2<f64>)>
    + 'a;

/// Mutate selected child rows using the finite box and explicit random generator.
/// Return the same finite matrix shape, including the empty matrix when no rows were selected.
pub type GeneticMutationCallback<'a> =
    dyn FnMut(ArrayView2<'_, f64>, &DesignBox, &mut dyn RngCore) -> Result<Array2<f64>> + 'a;

/// Replace any genetic stage with a native mutable callback. None keeps its named strategy.
/// Closure captures supply operator options. The solver validates outputs before model work.
#[derive(Default)]
pub struct GeneticOperators<'a> {
    /// Optional original-scalar fitness mapping.
    pub fitness: Option<&'a mut GeneticFitnessCallback<'a>>,
    /// Optional zero-based parent-pair selection.
    pub selection: Option<&'a mut GeneticSelectionCallback<'a>>,
    /// Optional paired-child construction.
    pub crossover: Option<&'a mut GeneticCrossoverCallback<'a>>,
    /// Optional selected-row mutation, called even when no rows are selected.
    pub mutation: Option<&'a mut GeneticMutationCallback<'a>>,
}

/// Minimize a scalar with mixed-domain genetic variation, selection-mode survival, and age replacement.
/// Inputs use existing genetic options plus original physical constraints and integer policies.
/// Return separate work counts and original-model incumbent evidence. The global incumbent
/// survives every population replacement.
/// Under `FeasibleFirst` (default), survival is feasible first, and age never replaces a feasible
/// member with an infeasible trial. Under `ScalarMerit`, survival compares merits, the default
/// fitness reads the merits, and age replaces a member without the feasibility restriction.
pub fn genetic_algorithm_with_domain(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &GeneticAlgorithmOptions,
    feasibility: &PopulationFeasibilityOptions,
    progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    genetic_algorithm_with_callbacks(
        problem,
        initial,
        rng,
        options,
        feasibility,
        &mut PopulationCallbacks::default(),
        &mut GeneticOperators::default(),
        progress,
    )
}

/// Run mixed-domain genetic search with optional sampling, convergence, and genetic operators.
/// Inputs and outputs follow genetic_algorithm_with_domain. Custom fitness may change parent pressure;
/// survivor and global-incumbent comparisons still use the selection mode: original physical
/// feasibility first under `FeasibleFirst`, the merit under `ScalarMerit`.
/// Validate every operator's finite shape and parent indices before any trial model callback.
#[allow(clippy::too_many_arguments)]
pub fn genetic_algorithm_with_callbacks(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &GeneticAlgorithmOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    operators: &mut GeneticOperators<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    if callbacks.velocity_sampling.is_some() {
        return input_error("velocity sampling is supported only by particle swarm");
    }
    validate_feasibility_options(feasibility, true)?;

    validate_population(problem.bounds, initial, &options.population, 1)?;
    probability(options.crossover_rate, "crossover_rate")?;
    probability(options.mutation_rate, "mutation_rate")?;
    if let GeneticFitness::Normalized { exponent } = options.fitness {
        nonnegative(exponent, "fitness exponent")?;
    }
    if options.selection == (GeneticSelection::Tournament { size: 0 }) {
        return input_error("tournament size must be positive");
    }
    if let GeneticMutation::Gaussian { relative_scale } = options.mutation {
        nonnegative(relative_scale, "mutation relative_scale")?;
    }
    if feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
        return input_error(
            "the genetic algorithm needs finite objectives for selection; it cannot skip the objective at infeasible designs",
        );
    }
    if options.reuse_equal_designs {
        return input_error(
            "the domain genetic algorithm reads PopulationFeasibilityOptions::reuse_equal_designs, not GeneticAlgorithmOptions::reuse_equal_designs",
        );
    }
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let bounds = problem.bounds;
    let d = bounds.dimension();
    let n = options.population.population_size;
    let selection = feasibility.constraint_selection;
    let scalar_merit = selection == ConstraintSelection::ScalarMerit;
    // A member can be selected only with a finite ranked value: objective, or merit under scalar-merit.
    let has_finite_member = |state: &[FeasiblePopulationCandidate]| {
        state
            .iter()
            .any(|row| ranked_value(row, selection).is_some_and(f64::is_finite))
    };
    let mut run = PhysicalPopulationRun::new(&options.population, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);
    let (mut state, stop) =
        initialize_physical(problem, initial, rng, &domain, &mut run, callbacks)?;
    let initial_state = state.clone();
    // A fixed domain without a finite ranked value already stops with `NoFiniteCandidate`.
    if let Some(status) = stop {
        return Ok(run.finish(problem, initial_state, state, status));
    }
    let mut ages = vec![1usize; n];
    let mut status = FeasiblePopulationStop::MaxIterations;
    for iteration in 1..=options.population.max_iterations {
        if !has_finite_member(&state) {
            status = FeasiblePopulationStop::NoFiniteCandidate;
            break;
        }
        let previous = state.clone();
        let previous_best = physical_incumbent(&run).cloned();
        let values: Vec<_> = state.iter().map(|x| ranked_value(x, selection)).collect();
        let fitness = if let Some(callback) = operators.fitness.as_mut() {
            callback(&values)?
        } else if scalar_merit || state.iter().all(|x| x.physically_feasible) {
            // Scalar-merit reads only the merits, so no rank weights by feasibility apply.
            genetic_fitness(&values, options.fitness)
        } else {
            // Rank by physical comparison, avoiding penalties that mix units or overflow.
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|&a, &b| candidate_order(&state[a], &state[b], selection));
            let mut weights = vec![0.0; n];
            for (rank, index) in order.into_iter().enumerate() {
                weights[index] = (n - rank) as f64;
            }
            weights
        };
        if fitness.len() != n || fitness.iter().any(|x| !x.is_finite()) {
            return input_error(
                "genetic fitness must return one finite value per population member",
            );
        }
        if operators.selection.is_none()
            && options.selection == GeneticSelection::RouletteWheel
            && (fitness.iter().any(|x| *x < 0.0) || !fitness.iter().any(|x| *x > 0.0))
        {
            return input_error(
                "native roulette selection requires nonnegative fitness with positive mass",
            );
        }
        let parents = if let Some(callback) = operators.selection.as_mut() {
            callback(&fitness, n / 2, rng)?
        } else {
            (0..n / 2)
                .map(|_| {
                    let a = select_parent(&fitness, None, options.selection, rng);
                    [a, select_parent(&fitness, Some(a), options.selection, rng)]
                })
                .collect()
        };
        if parents.iter().flatten().any(|&x| x >= n) {
            return input_error("genetic selection returned an out-of-range parent index");
        }
        validate_matrix_size(parents.len(), d)?;
        let starting = physical_points(&state, d);
        let mut offspring = starting.clone();
        let mut crossed = vec![false; n];
        let crossover_factors: Vec<f64> = parents.iter().map(|_| rng.random::<f64>()).collect();
        let perform: Vec<_> = crossover_factors
            .iter()
            .map(|&draw| draw < options.crossover_rate)
            .collect();
        let selected: Vec<_> = parents
            .iter()
            .zip(&perform)
            .filter_map(|(p, &yes)| yes.then_some(*p))
            .collect();
        if !selected.is_empty() {
            let one =
                Array2::from_shape_fn((selected.len(), d), |(i, j)| starting[(selected[i][0], j)]);
            let two =
                Array2::from_shape_fn((selected.len(), d), |(i, j)| starting[(selected[i][1], j)]);
            let fitness_one: Vec<_> = selected.iter().map(|p| fitness[p[0]]).collect();
            let fitness_two: Vec<_> = selected.iter().map(|p| fitness[p[1]]).collect();
            let (child_one, child_two) = if let Some(callback) = operators.crossover.as_mut() {
                callback(one.view(), two.view(), &fitness_one, &fitness_two, rng)?
            } else {
                let mut first = one.clone();
                let mut second = two.clone();
                for i in 0..selected.len() {
                    let factor = rng.random::<f64>();
                    let (better, worse) = if fitness_one[i] > fitness_two[i] {
                        (one.row(i), two.row(i))
                    } else {
                        (two.row(i), one.row(i))
                    };
                    for j in 0..d {
                        let (a, b) = match options.crossover {
                            GeneticCrossover::Heuristic => {
                                (better[j], better[j] + factor * (better[j] - worse[j]))
                            }
                            GeneticCrossover::Arithmetic => (
                                factor * one[(i, j)] + (1.0 - factor) * two[(i, j)],
                                factor * two[(i, j)] + (1.0 - factor) * one[(i, j)],
                            ),
                            GeneticCrossover::VariableExchange => {
                                if rng.random::<bool>() {
                                    (one[(i, j)], two[(i, j)])
                                } else {
                                    (two[(i, j)], one[(i, j)])
                                }
                            }
                        };
                        // Native extrapolation can overflow toward a face. Clip before finite validation.
                        first[(i, j)] = a.clamp(bounds.lower()[j], bounds.upper()[j]);
                        second[(i, j)] = b.clamp(bounds.lower()[j], bounds.upper()[j]);
                    }
                }
                (first, second)
            };
            if child_one.dim() != one.dim()
                || child_two.dim() != one.dim()
                || child_one
                    .iter()
                    .chain(child_two.iter())
                    .any(|x| !x.is_finite())
            {
                return input_error(
                    "genetic crossover must return two finite matrices matching selected parents",
                );
            }
            let mut selected_row = 0;
            for (pair, &yes) in perform.iter().enumerate() {
                if yes {
                    for (offset, child) in [
                        (0, child_one.row(selected_row)),
                        (1, child_two.row(selected_row)),
                    ] {
                        if let Some(row) = pair
                            .checked_mul(2)
                            .and_then(|x| x.checked_add(offset))
                            .filter(|&x| x < n)
                        {
                            offspring
                                .row_mut(row)
                                .assign(&domain.project(child, bounds)?);
                            crossed[row] = true;
                        }
                    }
                    selected_row += 1;
                }
            }
        }
        let mutation_factors: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
        let mutated: Vec<_> = mutation_factors
            .iter()
            .map(|&draw| draw < options.mutation_rate)
            .collect();
        let selected_rows: Vec<_> = (0..n).filter(|&i| mutated[i]).collect();
        let selected_points = Array2::from_shape_fn((selected_rows.len(), d), |(i, j)| {
            offspring[(selected_rows[i], j)]
        });
        let mutation = if selected_rows.is_empty() {
            selected_points.clone()
        } else if let Some(callback) = operators.mutation.as_mut() {
            callback(selected_points.view(), bounds, rng)?
        } else {
            let mut mutation = selected_points.clone();
            for mut row in mutation.rows_mut() {
                match options.mutation {
                    GeneticMutation::UniformCoordinate => {
                        let j = rng.random_range(0..d);
                        let fraction = rng.random::<f64>();
                        row[j] =
                            bounds.lower()[j] * (1.0 - fraction) + bounds.upper()[j] * fraction;
                    }
                    GeneticMutation::Gaussian { relative_scale } => {
                        for j in 0..d {
                            if bounds.lower()[j] != bounds.upper()[j] {
                                row[j] = (row[j]
                                    + standard_normal(rng)
                                        * relative_scale
                                        * (bounds.upper()[j] - bounds.lower()[j]))
                                    .clamp(bounds.lower()[j], bounds.upper()[j]);
                            }
                        }
                    }
                }
            }
            mutation
        };
        if mutation.dim() != selected_points.dim() || mutation.iter().any(|x| !x.is_finite()) {
            return input_error(
                "genetic mutation must return a finite matrix matching selected rows",
            );
        }
        let mut candidates = offspring.clone();
        for (i, &row) in selected_rows.iter().enumerate() {
            candidates
                .row_mut(row)
                .assign(&domain.project(mutation.row(i), bounds)?);
        }
        let changed: Vec<_> = crossed
            .iter()
            .zip(&mutated)
            .map(|(a, b)| *a || *b)
            .collect();
        let reused = matching_population_rows(&candidates, &starting, &changed);
        let mut evaluation_is_reused: Vec<_> = reused.iter().map(Option::is_some).collect();
        // Under `reuse_equal_designs`, a changed row can also reuse an observation of an earlier
        // generation or of an equal sibling in this batch.
        let pending: Vec<usize> = (0..n)
            .filter(|&row| changed[row] && reused[row].is_none())
            .collect();
        let stored = run.reuse_flags(pending.iter().map(|&row| candidates.row(row)));
        for (&row, &hit) in pending.iter().zip(&stored) {
            evaluation_is_reused[row] |= hit;
        }
        let required = stored.iter().filter(|hit| !**hit).count();
        if let Some(stop) = run.reserve_batch(required, problem.constraints.is_some()) {
            status = stop;
            break;
        }
        // The new candidates are independent, so they form one callback batch per channel.
        let mut observed = run
            .evaluate_rows(
                problem,
                &domain,
                candidates.select(Axis(0), &pending).view(),
            )?
            .into_iter();
        let mut accepted = vec![false; n];
        for row in 0..n {
            let trial = if let Some(known) = reused[row] {
                previous[known].clone()
            } else if changed[row] {
                observed
                    .next()
                    .expect("one observation per changed new candidate")
            } else {
                previous[row].clone()
            };
            ages[row] = ages[row].saturating_add(1);
            // Under feasible-first, age alone cannot replace a feasible member with an infeasible
            // trial. Scalar-merit has no feasibility restriction.
            let age_replace = ages[row] > options.maximum_population_age
                && (scalar_merit || trial.physically_feasible || !state[row].physically_feasible);
            if candidate_better(&trial, &state[row], selection) || age_replace {
                state[row] = trial;
                if changed[row] {
                    ages[row] = 1;
                }
                accepted[row] = true;
            }
        }
        let details =
            options
                .population
                .history
                .algorithm_details
                .then(|| PopulationDetails::Genetic {
                    starting_population: starting,
                    fitness,
                    parent_indices: parents,
                    offspring,
                    candidates,
                    crossed,
                    crossover_factors,
                    mutated,
                    mutation_factors,
                    evaluation_is_reused,
                    accepted,
                    ages: ages.clone(),
                });
        if run.record(iteration, &state, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        if run.threshold_reached() {
            status = FeasiblePopulationStop::ObjectiveThreshold;
            break;
        }
        if let Some(stop) = physical_convergence(
            &run,
            &state,
            Some(&previous),
            previous_best.as_ref(),
            iteration,
            callbacks,
        )? {
            status = stop;
            break;
        }
    }
    // No observation had a finite ranked value. The merit incumbent is the lowest merit, so it is
    // finite exactly when some observation had a finite merit.
    let no_finite_observation = match selection {
        ConstraintSelection::FeasibleFirst => run.best_objective.is_none(),
        ConstraintSelection::ScalarMerit => !run
            .best_merit
            .as_ref()
            .and_then(|x| x.merit)
            .is_some_and(f64::is_finite),
    };
    if no_finite_observation && !state.is_empty() {
        status = FeasiblePopulationStop::NoFiniteCandidate;
    }
    Ok(run.finish(problem, initial_state, state, status))
}

/// Order candidates with `candidate_better` of the selection mode: physical feasibility, then
/// original scalar or physical violation under `FeasibleFirst`; the merit under `ScalarMerit`.
/// Equal evidence stays equal, so stable sorting retains its input order.
fn candidate_order(
    a: &FeasiblePopulationCandidate,
    b: &FeasiblePopulationCandidate,
    selection: ConstraintSelection,
) -> std::cmp::Ordering {
    if candidate_better(a, b, selection) {
        std::cmp::Ordering::Less
    } else if candidate_better(b, a, selection) {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

/// Minimize a scalar with full-covariance adaptation over a constrained mixed domain.
/// Inputs use one finite initial mean, explicit randomness, existing CMA-ES options, and domain policies.
/// Project every offspring before both original callbacks. Under `FeasibleFirst` (default), rank
/// finite parents by physical feasibility first, and let the sampling-spread test stop only a
/// physically feasible population (or `StopWithEvidence`). Under `ScalarMerit`, select, rank, and
/// test the spread of finite merits, without a feasibility gate.
/// Return separate work counts, original incumbents, and optional covariance diagnostics.
/// Exclude singleton integer coordinates from adaptation. A contracted distribution can still miss
/// other lattice points. Sampling spread does not establish discrete or global optimality.
pub fn covariance_matrix_adaptation_with_domain(
    problem: &mut PopulationProblem<'_, '_>,
    initial_mean: ArrayView1<'_, f64>,
    rng: &mut (impl Rng + 'static),
    options: &CovarianceMatrixAdaptationOptions,
    feasibility: &PopulationFeasibilityOptions,
    progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    covariance_matrix_adaptation_with_callbacks(
        problem,
        initial_mean,
        rng,
        options,
        feasibility,
        &mut PopulationCallbacks::default(),
        progress,
    )
}

/// Run mixed-domain full-covariance adaptation with an optional immutable convergence callback.
/// Inputs and outputs follow covariance_matrix_adaptation_with_domain. Sampling remains Gaussian;
/// callbacks.sampling is rejected because it would replace the defining Gaussian distribution.
/// A custom convergence decision replaces the sampling-spread test and passes the same feasibility
/// gate (see `PopulationCallbacks::convergence`). Finite-objective and physical qualification of
/// the returned point still decide `success`.
#[allow(clippy::too_many_arguments)]
pub fn covariance_matrix_adaptation_with_callbacks(
    problem: &mut PopulationProblem<'_, '_>,
    initial_mean: ArrayView1<'_, f64>,
    rng: &mut (impl Rng + 'static),
    options: &CovarianceMatrixAdaptationOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    if callbacks.velocity_sampling.is_some() {
        return input_error("velocity sampling is supported only by particle swarm");
    }
    validate_feasibility_options(feasibility, true)?;

    if callbacks.sampling.is_some() {
        return input_error(
            "CMA-ES uses its Gaussian distribution; initialization sampling callbacks are unsupported",
        );
    }
    if feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
        return input_error(
            "CMA-ES selects parents among finite objectives; it cannot skip the objective at infeasible designs",
        );
    }
    let bounds = problem.bounds;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    validate_widths(bounds)?;
    crate::evaluation::validate_point(initial_mean, &crate::PointBounds::from(bounds))?;
    let projected_mean = domain.project(initial_mean, bounds)?;
    let initial_mean = projected_mean.view();
    positive(options.initial_step_size, "initial_step_size")?;
    nonnegative(options.point_tolerance, "point_tolerance")?;
    nonnegative(options.objective_tolerance, "objective_tolerance")?;
    validate_history(&options.history)?;
    if options.population_size.is_some_and(|n| n < 4) {
        return input_error("CMA-ES population_size must be at least four");
    }
    let widths = bounds.lengths();
    let free: Vec<usize> = (0..bounds.dimension())
        .filter(|&i| widths[i] > 0.0 && !domain.intervals.iter().any(|&(j, a, b)| i == j && a == b))
        .collect();
    let d = free.len();
    let n = options
        .population_size
        .unwrap_or_else(|| 4 + (3.0 * (d.max(1) as f64).ln()).floor() as usize);
    validate_matrix_size(n, bounds.dimension())?;
    validate_matrix_size(d, d)?;
    let shared = PopulationOptions {
        population_size: n,
        max_iterations: options.max_iterations,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        population_tolerance: Some(options.objective_tolerance),
        invalid_objective: options.invalid_objective,
        retain_populations: options.retain_populations,
        history: options.history.clone(),
        ..PopulationOptions::default()
    };
    let mut run = PhysicalPopulationRun::new(&shared, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);
    let mut state = Vec::new();
    run.initial_plan = Some(initial_mean.insert_axis(Axis(0)).to_owned());
    if let Some(stop) = run.reserve_batch(1, problem.constraints.is_some()) {
        return Ok(run.finish(problem, Vec::new(), state, stop));
    }
    state.push(run.evaluate(problem, &domain, initial_mean.to_owned())?);
    let initial_state = state.clone();
    if d == 0 {
        // No generation can change the only design. The other population methods use the same
        // rule: `NoFiniteCandidate` when that design has no finite ranked value.
        let stop = fixed_domain_stop(&state, feasibility.constraint_selection);
        return Ok(run.finish(problem, initial_state, state, stop));
    }
    let dimension = d as f64;
    let mu = n / 2;
    let mut weights: Vec<f64> = (1..=mu)
        .map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln())
        .collect();
    let total: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    let effective = 1.0 / weights.iter().map(|x| x * x).sum::<f64>();
    let cc = (4.0 + effective / dimension) / (dimension + 4.0 + 2.0 * effective / dimension);
    let cs = (effective + 2.0) / (dimension + effective + 5.0);
    let c1 = 2.0 / ((dimension + 1.3).powi(2) + effective);
    let cmu = (1.0 - c1)
        .min(2.0 * (effective - 2.0 + 1.0 / effective) / ((dimension + 2.0).powi(2) + effective));
    let damping = 1.0 + cs + 2.0 * (((effective - 1.0) / (dimension + 1.0)).sqrt() - 1.0).max(0.0);
    let expected_norm =
        dimension.sqrt() * (1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension.powi(2)));
    let mut mean = DVector::from_iterator(
        d,
        free.iter()
            .map(|&i| (initial_mean[i] - bounds.lower()[i]) / widths[i]),
    );
    let mut covariance = DMatrix::<f64>::identity(d, d);
    // Eigenpairs of the covariance, C = V diag(lambda) V^T. The update step produces them, so
    // the next generation samples from them without a second decomposition.
    let mut eigenvalues = DVector::<f64>::from_element(d, 1.0);
    let mut eigenvectors = DMatrix::<f64>::identity(d, d);
    let mut pc = DVector::<f64>::zeros(d);
    let mut ps = DVector::<f64>::zeros(d);
    let mut sigma = options.initial_step_size;
    let mut status = FeasiblePopulationStop::MaxIterations;
    for iteration in 1..=options.max_iterations {
        if let Some(stop) = run.reserve_batch(n, problem.constraints.is_some()) {
            status = stop;
            break;
        }
        // Only a custom convergence callback reads the previous population.
        let previous = callbacks.convergence.is_some().then(|| state.clone());
        let previous_best = physical_incumbent(&run).cloned();
        // Sampling root C^(1/2) = V diag(sqrt(lambda)) V^T.
        let root =
            scaled_columns(&eigenvectors, &eigenvalues.map(f64::sqrt)) * eigenvectors.transpose();
        let starting_mean = physical_mean(&mean, &free, initial_mean, bounds);
        let starting_covariance = covariance.clone();
        let starting_sigma = sigma;
        let mut normalized = Vec::with_capacity(n);
        let mut points = Array2::zeros((n, bounds.dimension()));
        let mut sampling_finite = true;
        for row in 0..n {
            let z = DVector::from_fn(d, |_, _| standard_normal(rng));
            let mut sampled = &mean + sigma * (&root * z);
            if sampled.iter().any(|x| !x.is_finite()) {
                sampling_finite = false;
                break;
            }
            for value in sampled.iter_mut() {
                *value = match options.boundary_repair {
                    CovarianceBoundaryRepair::Mirrored => 1.0 - (value.rem_euclid(2.0) - 1.0).abs(),
                    CovarianceBoundaryRepair::Clipped => value.clamp(0.0, 1.0),
                };
            }
            let physical = domain.project(
                physical_mean(&sampled, &free, initial_mean, bounds).view(),
                bounds,
            )?;
            points.row_mut(row).assign(&physical);
            // Adapt from observed repaired lattice steps, never from an unevaluated latent design.
            normalized.push(DVector::from_iterator(
                d,
                free.iter()
                    .map(|&j| (physical[j] - bounds.lower()[j]) / widths[j]),
            ));
        }
        if !sampling_finite {
            status = FeasiblePopulationStop::NumericalError;
            break;
        }
        // The sampled offspring are independent, so they form one callback batch per channel.
        state = run.evaluate_rows(problem, &domain, points.view())?;
        // Parents come from the offspring with a finite ranked value, in selection-mode order.
        let selection = feasibility.constraint_selection;
        let mut order: Vec<usize> = (0..n)
            .filter(|&i| ranked_value(&state[i], selection).is_some_and(f64::is_finite))
            .collect();
        order.sort_by(|&a, &b| candidate_order(&state[a], &state[b], selection));
        if order.len() < mu {
            run.record(iteration, &state, None, &mut progress);
            status = FeasiblePopulationStop::InsufficientValidOffspring;
            break;
        }
        let selected = order[..mu].to_vec();
        let steps: Vec<DVector<f64>> = selected
            .iter()
            .map(|&i| (&normalized[i] - &mean) / sigma)
            .collect();
        let mut mean_step = DVector::zeros(d);
        let mut next_mean = DVector::zeros(d);
        for (parent, &index) in selected.iter().enumerate() {
            mean_step += weights[parent] * &steps[parent];
            next_mean += weights[parent] * &normalized[index];
        }
        let whitened = inverse_root_product(&eigenvalues, &eigenvectors, &mean_step);
        ps = (1.0 - cs) * ps + (cs * (2.0 - cs) * effective).sqrt() * whitened;
        let step_path_norm = ps.iter().fold(0.0f64, |norm, x| norm.hypot(*x));
        if !step_path_norm.is_finite() {
            run.record(iteration, &state, None, &mut progress);
            status = FeasiblePopulationStop::NumericalError;
            break;
        }
        let correction = (1.0 - (1.0 - cs).powf(2.0 * iteration as f64)).sqrt();
        let use_path = step_path_norm / correction / expected_norm < 1.4 + 2.0 / (dimension + 1.0);
        pc *= 1.0 - cc;
        if use_path {
            pc += (cc * (2.0 - cc) * effective).sqrt() * &mean_step;
        }
        let mut rank_mu = DMatrix::<f64>::zeros(d, d);
        for (weight, step) in weights.iter().zip(&steps) {
            rank_mu += *weight * step * step.transpose();
        }
        let old_weight = 1.0 - c1 - cmu + if use_path { 0.0 } else { c1 * cc * (2.0 - cc) };
        let proposed = old_weight * &covariance + c1 * &pc * pc.transpose() + cmu * rank_mu;
        let Some((mut next_values, next_vectors)) = symmetric_eigensystem(&proposed) else {
            run.record(iteration, &state, None, &mut progress);
            status = FeasiblePopulationStop::NumericalError;
            break;
        };
        let maximum = next_values.iter().copied().fold(0.0, f64::max).max(1e-300);
        for value in next_values.iter_mut() {
            *value = value.max(maximum * 1e-14);
        }
        covariance = scaled_columns(&next_vectors, &next_values) * next_vectors.transpose();
        eigenvalues = next_values;
        eigenvectors = next_vectors;
        let exponent = cs / damping * (step_path_norm / expected_norm - 1.0);
        sigma *= exponent.clamp(-50.0, 50.0).exp();
        mean = next_mean;
        // Arithmetic that lost the distribution state has no valid record or convergence evidence.
        if !sigma.is_finite()
            || covariance
                .iter()
                .chain(pc.iter())
                .chain(ps.iter())
                .any(|x| !x.is_finite())
        {
            run.record(iteration, &state, None, &mut progress);
            status = FeasiblePopulationStop::NumericalError;
            break;
        }
        let details = shared.history.algorithm_details.then(|| {
            PopulationDetails::CovarianceMatrixAdaptation {
                free_indices: free.clone(),
                starting_mean,
                mean: physical_mean(&mean, &free, initial_mean, bounds),
                starting_covariance: matrix_to_array(&starting_covariance),
                covariance: matrix_to_array(&covariance),
                starting_step_size: starting_sigma,
                step_size: sigma,
                covariance_path: Array1::from_iter(pc.iter().copied()),
                step_size_path: Array1::from_iter(ps.iter().copied()),
                selected_indices: selected,
                recombination_weights: weights.clone(),
            }
        });
        if run.record(iteration, &state, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        // Test convergence first. A contracted distribution with flat values meets the stated test,
        // even when its step size has left the numerical range.
        let sampling_scale = sigma * eigenvalues.iter().copied().fold(0.0, f64::max).sqrt();
        if callbacks.convergence.is_some() {
            if let Some(stop) = physical_convergence(
                &run,
                &state,
                previous.as_deref(),
                previous_best.as_ref(),
                iteration,
                callbacks,
            )? {
                status = stop;
                break;
            }
        } else {
            let (spread, _) = physical_population_checks(
                &state,
                Some(options.objective_tolerance),
                feasibility.constraint_selection,
            );
            if sampling_scale <= options.point_tolerance
                && spread
                && convergence_gate(&state, feasibility)
            {
                status = FeasiblePopulationStop::SamplingSpread;
                break;
            }
        }
        if !sampling_scale.is_finite() || sigma <= f64::MIN_POSITIVE {
            status = FeasiblePopulationStop::NumericalError;
            break;
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}

/// Evaluate one or more minimization objectives at one finite bounded design, or at a batch of rows.
///
/// Return a vector with the same length at every invocation. No scalarization is performed here.
/// Pareto search requires two or more objectives. `merit::ObjectiveEvaluator` accepts one or more
/// columns and scalarizes two or more with its merit policy.
/// Implementations can hold mutable state and have no thread-safety requirement.
/// The row-batch methods follow `Objective`: by default each design is one `evaluate` call.
pub trait MultiObjective {
    /// Return the objective vector at point, or a typed callback failure.
    /// Nonfinite coordinates in the response follow ParetoSearchOptions::invalid_objective.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;

    /// Report whether Pareto search sends each initial population and offspring batch to
    /// `evaluate_rows` in one call. The default `false` keeps one call and one counted batch per design.
    /// With `true`, the whole batch runs before any vector is checked, as for `Objective`.
    fn accepts_row_batches(&self) -> bool {
        false
    }

    /// Return one objective vector per row of `points`, as one row of the output matrix.
    ///
    /// The default calls `evaluate` once per row and stops at the first error or at an unequal
    /// vector length. Solvers call this method only when `accepts_row_batches` returns true, and
    /// never with an empty matrix. Another output row count is an evaluation error.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let mut rows = Vec::with_capacity(points.nrows());
        for point in points.rows() {
            rows.push(self.evaluate(point)?);
        }
        let width = rows.first().map_or(0, Array1::len);
        let mut values = Array2::zeros((rows.len(), width));
        for (mut target, row) in values.rows_mut().into_iter().zip(&rows) {
            if row.len() != width {
                return Err(DesignOptError::Evaluation(
                    "Pareto objective must return a constant vector length".into(),
                ));
            }
            target.assign(row);
        }
        Ok(values)
    }
}

impl<F> MultiObjective for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self(point)
    }
}

/// Use a closure that maps a matrix of design rows to a matrix of objective rows as a row-batch
/// vector objective.
///
/// The closure receives one design per row and returns one objective vector per row, as the rows
/// of its output. A single design arrives as a matrix with one row.
pub struct RowBatchMultiObjective<F> {
    callback: F,
}

impl<F> RowBatchMultiObjective<F>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
{
    /// Own a mutable `(design rows) -> one objective row per design` closure.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> MultiObjective for RowBatchMultiObjective<F>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
{
    /// Send `point` as a one-row matrix and return its only objective row.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        let values = (self.callback)(point.insert_axis(Axis(0)))?;
        if values.nrows() != 1 {
            return Err(DesignOptError::Evaluation(
                "row-batch Pareto objective must return one row per design row".into(),
            ));
        }
        Ok(values.row(0).to_owned())
    }

    /// Accept complete row batches. This is the purpose of the adapter.
    fn accepts_row_batches(&self) -> bool {
        true
    }

    /// Send all rows to the closure in one call.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        (self.callback)(points)
    }
}

/// Evaluated bounded designs and their vector observations, without scalarization.
#[derive(Debug, Clone)]
pub struct MultiobjectivePopulation {
    /// One finite box-feasible design per row.
    pub points: Array2<f64>,
    /// One finite objective vector per design. None marks an invoked nonfinite observation.
    pub objectives: Vec<Option<Array1<f64>>>,
}

/// Pareto search controls. All objectives are minimized in their raw units.
#[derive(Debug, Clone)]
pub struct ParetoSearchOptions {
    /// Optional clone-shared total callback-row ledger. None starts an unlimited per-run ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Population size, at least two. The default is 100.
    pub population_size: usize,
    /// Offspring rows per generation. None matches population_size.
    pub offspring_size: Option<usize>,
    /// Maximum completed generations. The default is 100.
    pub max_iterations: usize,
    /// Hard total objective and constraint callback-row budget, including initialization.
    /// `None` is unlimited, as in DesignOptPy.
    pub max_evaluations: Option<usize>,
    /// Per-child probability of convex parental crossover, in `[0, 1]`.
    pub crossover_rate: f64,
    /// Per-coordinate mutation probability, in `[0, 1]`.
    pub mutation_rate: f64,
    /// Finite nonnegative Gaussian mutation standard deviation relative to each box width.
    pub mutation_scale: f64,
    /// Positive number of unchanged-archive generations required for stall convergence.
    pub max_stall_iterations: usize,
    /// Finite nonnegative significant-dominance margin and archive-change threshold in raw units.
    pub front_tolerance: f64,
    /// Optional positive cap on archive rows. Crowding distance selects representatives.
    pub archive_size_limit: Option<usize>,
    /// Sampler used to fill missing initial design rows.
    pub sampling: PopulationSampling,
    /// Policy for callback vectors with any nonfinite component.
    pub invalid_objective: InvalidObjectivePolicy,
    /// Retain initial and final evaluated populations. The finite archive is always returned.
    pub retain_populations: bool,
    /// Retain generation records, optional population snapshots, and optional selection evidence.
    pub history: PopulationHistoryOptions,
    /// Optional hypervolume target. None, the default, runs without a target and changes nothing.
    /// With a target, the search stops with `ObjectiveThreshold` after the first archive update,
    /// including the initial archive, whose hypervolume reaches the target. The target is a second
    /// success besides the archive stall; a stall before the target still reports `Converged`.
    pub hypervolume_target: Option<HypervolumeTarget>,
    /// Preprocessing, slicing shortcuts, and threads of the target hypervolume. The default keeps
    /// the exact slicing on one thread. Only a run with `hypervolume_target` computes the measure.
    /// `workers` changes only the run time. The other options can change the last bits of the
    /// measure, and so a stop decision at the target boundary; see `HypervolumeOptions`.
    pub hypervolume_options: HypervolumeOptions,
}

impl Default for ParetoSearchOptions {
    fn default() -> Self {
        Self {
            evaluation_ledger: None,
            population_size: 100,
            offspring_size: None,
            max_iterations: 100,
            max_evaluations: None,
            crossover_rate: 0.8,
            mutation_rate: 0.2,
            mutation_scale: 0.1,
            max_stall_iterations: 10,
            front_tolerance: 1e-6,
            archive_size_limit: None,
            sampling: PopulationSampling::Uniform,
            invalid_objective: InvalidObjectivePolicy::Error,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
            hypervolume_target: None,
            hypervolume_options: HypervolumeOptions::default(),
        }
    }
}

/// One completed Pareto generation, including archive-change stopping evidence.
#[derive(Debug, Clone)]
pub struct ParetoIteration {
    /// One-based completed generation index.
    pub iteration: usize,
    /// Total callback invocations, including initialization and invalid observations.
    pub evaluations: usize,
    /// Total nonfinite observations under the Reject policy.
    pub invalid_evaluations: usize,
    /// Maximum nearest-neighbor distance between equally sized successive objective archives.
    /// Infinity means the archive size changed or the previous archive was empty.
    pub front_change: f64,
    /// Number of successive archive changes no greater than front_tolerance.
    pub stall_iterations: usize,
    /// Archive hypervolume after this generation. None without a target, or when it overflows.
    pub hypervolume: Option<f64>,
    /// Optional finite nondominated design rows. Present when history.populations is true.
    pub pareto_designs: Option<Array2<f64>>,
    /// Optional aligned archive objective rows, in raw objective units.
    pub pareto_objectives: Option<Array2<f64>>,
    /// Optional evaluated survivor rows and vector observations.
    pub population: Option<MultiobjectivePopulation>,
    /// Optional children made and evaluated in this generation, in generation order: the clipped
    /// designs and their raw objective vectors (None marks an invalid vector under Reject).
    /// Present when `history.populations` is true, as DesignOptPy `offspring` and
    /// `offspring_objectives` are. Each retained record adds `offspring_size` rows of memory;
    /// `history.populations = false` drops them together with the survivor snapshots.
    pub offspring: Option<MultiobjectivePopulation>,
    /// Optional nondominance ranks used for survivor selection, aligned with the survivor rows.
    /// Ranks describe combined parents and offspring. Present when history.algorithm_details is true.
    pub selection_ranks: Option<Vec<usize>>,
    /// Optional combined-front crowding distances used to select the aligned survivor rows.
    /// Boundary rows have infinite distance. Present when history.algorithm_details is true.
    pub selection_crowding: Option<Vec<f64>>,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe every completed Pareto generation and return true to request termination.
pub type ParetoProgressCallback<'a> = dyn FnMut(&ParetoIteration) -> bool + 'a;

/// Finite nondominated archive, stopping evidence, and optional population diagnostics.
#[derive(Debug, Clone)]
pub struct ParetoResult {
    /// Solver stop before any shared-ledger denial overrides public qualification.
    pub solver_status: PopulationStop,
    /// Actual shared callback rows and callback invocations, including nested work.
    pub counts: EvaluationCounts,
    /// Planned projected initial designs, retained independently from evaluated rows.
    pub planned_initial_population: Option<Array2<f64>>,
    /// False means the initial or required final observation was unavailable.
    pub qualification_available: bool,
    /// Finite box-feasible archive designs. Zero rows means no finite tradeoff was observed.
    pub pareto_designs: Array2<f64>,
    /// Finite archive objectives, one objective per column. All columns are minimized.
    pub pareto_objectives: Array2<f64>,
    /// Callback vector length, or None when the budget allowed no callback invocation.
    pub objective_count: Option<usize>,
    /// Exact stopping reason. A populated archive does not turn a budget stop into success.
    pub status: PopulationStop,
    /// True only for an archive stall, fixed-bound convergence, or a reached hypervolume target with a
    /// nonempty finite archive. The archive stall shows only that variation found no material archive
    /// change; it proves neither a complete front nor Pareto stationarity.
    pub success: bool,
    /// True when at least one finite box-feasible archive design exists.
    pub feasible: bool,
    /// Completed offspring generations, independent of history retention.
    pub n_iterations: usize,
    /// Actual callback invocations, including invalid observations.
    pub evaluations: usize,
    /// Callback observations rejected for any nonfinite objective component.
    pub invalid_evaluations: usize,
    /// Total elapsed seconds.
    pub elapsed_seconds: f64,
    /// Optional evaluated initialization rows. Empty when complete initialization is denied.
    pub initial_population: Option<MultiobjectivePopulation>,
    /// Optional evaluated final survivor rows.
    pub final_population: Option<MultiobjectivePopulation>,
    /// Optional retained completed-generation records.
    pub history: Vec<ParetoIteration>,
    /// Hypervolume of the returned archive. None without a target, or when it overflows.
    pub final_hypervolume: Option<f64>,
    /// The requested hypervolume target: reference point and target value. None without a target.
    pub hypervolume_target: Option<HypervolumeTarget>,
    /// Copy of the generator before the first draw of this run, when the generator is a
    /// `ChaCha8Rng`. Passing a clone of it as the generator, with the same inputs, options, and
    /// deterministic callbacks, repeats the run. `None` for another generator type. Native seeds do
    /// not reproduce NumPy samples.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Approximate a finite-box Pareto front through dominance ranks and crowding selection.
///
/// Inputs are a mutable vector objective, finite-width box, optional feasible initial rows,
/// caller-owned RNG, options, and optional callback. Return finite nondominated observations with
/// counts and stopping evidence. General constraints are not represented by this interface.
/// Rank parents by nondominance, then crowding distance within each rank. Binary tournaments select
/// parents. Convex crossover and width-scaled Gaussian mutation generate clipped feasible offspring.
/// Rank combined parents and offspring to retain the best population_size rows. A separate archive
/// keeps all observed nondominated design/objective pairs, unless a crowding cap is requested.
/// Dominance requires no worse values in every column and improvement beyond front_tolerance in
/// one column. Stall uses symmetric nearest-neighbor Euclidean distance in raw objective units.
/// Changing an objective's units changes dominance tolerance and the stall criterion. Equal fronts
/// of different sizes count as changed. Archive stall does not certify a complete Pareto front.
/// Reserve every offspring generation before evaluation. Invalid observations rank after finite rows.
pub fn pareto_search(
    objective: &mut dyn MultiObjective,
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParetoSearchOptions,
    mut progress: Option<&mut ParetoProgressCallback<'_>>,
) -> Result<ParetoResult> {
    validate_widths(bounds)?;
    validate_history(&options.history)?;
    validate_initial(bounds, initial, options.population_size)?;
    if options.population_size < 2
        || options.offspring_size == Some(0)
        || options.max_stall_iterations == 0
        || options.archive_size_limit == Some(0)
    {
        return input_error(
            "Pareto search requires population >= 2 and positive offspring, stall, and archive limits",
        );
    }
    probability(options.crossover_rate, "crossover_rate")?;
    probability(options.mutation_rate, "mutation_rate")?;
    nonnegative(options.mutation_scale, "mutation_scale")?;
    nonnegative(options.front_tolerance, "front_tolerance")?;
    let target = options.hypervolume_target.as_ref();
    target.map(HypervolumeTarget::validate).transpose()?;
    let offspring_count = options.offspring_size.unwrap_or(options.population_size);
    let d = bounds.dimension();
    validate_matrix_size(options.population_size, d)?;
    validate_matrix_size(offspring_count, d)?;
    let combined_count = options
        .population_size
        .checked_add(offspring_count)
        .ok_or_else(|| {
            DesignOptError::InvalidInput("combined Pareto population size overflowed".into())
        })?;
    validate_matrix_size(combined_count, d)?;
    let started = Instant::now();
    let mut calls = MultiobjectiveCalls {
        ledger: options
            .evaluation_ledger
            .clone()
            .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default())),
        reservation: None,
        reserved_rows: 0,
        objective,
        expected: None,
        reference_width: target.map(|target| target.reference_point.len()),
        evaluations: 0,
        invalid: 0,
        policy: options.invalid_objective,
    };
    let initial_rng_state = copy_rng_state(&*rng);
    let planned = initial_designs(
        bounds,
        initial,
        options.population_size,
        options.sampling,
        rng,
    )?;
    let initial_plan = planned.clone();
    let initial_count = if calls.reserve_batch(options.population_size, options.max_evaluations) {
        options.population_size
    } else {
        0
    };
    let points = planned
        .slice_axis(Axis(0), Slice::from(..initial_count))
        .to_owned();
    // The initial rows are independent, so they form one objective batch.
    let values = calls.evaluate_rows(points.view())?;
    let mut state = MultiobjectivePopulation {
        points,
        objectives: values,
    };
    let initial_state = state.clone();
    let mut archive: Vec<(Array1<f64>, Array1<f64>)> = Vec::new();
    merge_archive(
        &mut archive,
        &state,
        options.front_tolerance,
        options.archive_size_limit,
    )?;
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut stall = 0;
    // Test the target first, so a run without a target copies no archive rows.
    let mut hypervolume = match target {
        Some(target) => target_hypervolume(
            &archive_objectives(&archive, calls.expected.unwrap_or(0)),
            target,
            &options.hypervolume_options,
        )?,
        None => None,
    };
    // Ranks of the survivors from the last combined ranking. None before the first generation.
    let mut survivor_ranks: Option<Vec<usize>> = None;
    let mut status = if initial_count < options.population_size {
        PopulationStop::MaxEvaluations
    } else if reaches_target(target, hypervolume) {
        PopulationStop::ObjectiveThreshold
    } else if bounds.lower() == bounds.upper() && !archive.is_empty() {
        PopulationStop::FixedBounds
    } else {
        PopulationStop::MaxIterations
    };
    if status == PopulationStop::MaxIterations {
        for iteration in 1..=options.max_iterations {
            if !calls.reserve_batch(offspring_count, options.max_evaluations) {
                status = PopulationStop::MaxEvaluations;
                break;
            }
            let current: Vec<Option<&Array1<f64>>> =
                state.objectives.iter().map(Option::as_ref).collect();
            let (ranks, crowding) = match survivor_ranks.take() {
                // The survivors are a rank-ordered prefix of the last combined ranking. Every
                // dominator of a survivor has a lower rank, so it survived too, and the rank of the
                // survivor among the survivors is the same. The crowding of a cut front changes,
                // so the crowding of every survivor front is computed again.
                Some(ranks) => {
                    let crowding =
                        front_crowding(&current, &lexicographic_order(&current), &ranks)?;
                    (ranks, crowding)
                }
                None => rank_and_crowding(&current, options.front_tolerance)?,
            };
            let mut offspring = Array2::zeros((offspring_count, d));
            for row in 0..offspring_count {
                let a = pareto_tournament(&ranks, &crowding, rng);
                let b = pareto_tournament(&ranks, &crowding, rng);
                let mix = if rng.random::<f64>() < options.crossover_rate {
                    rng.random::<f64>()
                } else {
                    1.0
                };
                for column in 0..d {
                    let mut x =
                        mix * state.points[(a, column)] + (1.0 - mix) * state.points[(b, column)];
                    if bounds.lower()[column] != bounds.upper()[column]
                        && rng.random::<f64>() < options.mutation_rate
                    {
                        x += standard_normal(rng)
                            * options.mutation_scale
                            * (bounds.upper()[column] - bounds.lower()[column]);
                    }
                    offspring[(row, column)] =
                        x.clamp(bounds.lower()[column], bounds.upper()[column]);
                }
            }
            if offspring.iter().any(|x| !x.is_finite()) {
                status = PopulationStop::NumericalError;
                break;
            }
            // The offspring are independent, so they form one objective batch.
            let values = calls.evaluate_rows(offspring.view())?;
            let children = MultiobjectivePopulation {
                points: offspring,
                objectives: values,
            };
            let previous_size = archive.len();
            let update = merge_archive(
                &mut archive,
                &children,
                options.front_tolerance,
                options.archive_size_limit,
            )?;
            let change = archive_change(previous_size, &update, &archive, |(_, y)| y);
            stall = if change <= options.front_tolerance {
                stall + 1
            } else {
                0
            };
            // The hypervolume depends only on the archive rows and their order. A merge that adds
            // no row keeps both, so the last value still holds.
            let mut archive_rows = None;
            if update.added
                && let Some(target) = target
            {
                let rows = archive_objectives(&archive, calls.expected.unwrap_or(0));
                hypervolume = target_hypervolume(&rows, target, &options.hypervolume_options)?;
                archive_rows = Some(rows);
            }
            // The children move into the combined population below; copy them only for a record.
            let offspring_record = ((options.history.retain || progress.is_some())
                && options.history.populations)
                .then(|| children.clone());
            let mut combined = Array2::zeros((combined_count, d));
            combined
                .slice_axis_mut(Axis(0), Slice::from(..options.population_size))
                .assign(&state.points);
            combined
                .slice_axis_mut(Axis(0), Slice::from(options.population_size..))
                .assign(&children.points);
            let mut combined_values = state.objectives;
            combined_values.extend(children.objectives);
            let combined_refs: Vec<Option<&Array1<f64>>> =
                combined_values.iter().map(Option::as_ref).collect();
            let (ranks, crowding) = rank_and_crowding(&combined_refs, options.front_tolerance)?;
            let mut ordered: Vec<usize> = (0..combined_count).collect();
            ordered.sort_by(|&a, &b| {
                ranks[a]
                    .cmp(&ranks[b])
                    .then_with(|| crowding[b].total_cmp(&crowding[a]))
            });
            let selected = &ordered[..options.population_size];
            survivor_ranks = Some(selected.iter().map(|&i| ranks[i]).collect());
            state = MultiobjectivePopulation {
                points: combined.select(ndarray::Axis(0), selected),
                // The selected indices are distinct, so each observation moves out once.
                objectives: selected
                    .iter()
                    .map(|&i| combined_values[i].take())
                    .collect(),
            };
            completed = iteration;
            let mut stopped = false;
            if options.history.retain || progress.is_some() {
                let snapshots = options.history.populations;
                let (designs, objectives) = if snapshots {
                    let objectives = archive_rows.take().unwrap_or_else(|| {
                        archive_objectives(&archive, calls.expected.unwrap_or(0))
                    });
                    (Some(archive_designs(&archive, d)), Some(objectives))
                } else {
                    (None, None)
                };
                let record = ParetoIteration {
                    iteration,
                    evaluations: calls.evaluations,
                    invalid_evaluations: calls.invalid,
                    front_change: change,
                    stall_iterations: stall,
                    hypervolume,
                    pareto_designs: designs,
                    pareto_objectives: objectives,
                    population: snapshots.then(|| state.clone()),
                    offspring: offspring_record,
                    selection_ranks: options
                        .history
                        .algorithm_details
                        .then(|| survivor_ranks.clone())
                        .flatten(),
                    selection_crowding: options
                        .history
                        .algorithm_details
                        .then(|| selected.iter().map(|&i| crowding[i]).collect()),
                    elapsed_seconds: started.elapsed().as_secs_f64(),
                };
                stopped = progress.as_mut().is_some_and(|callback| callback(&record));
                if options.history.retain {
                    retain_record(&mut history, record, &options.history, |x| x.iteration);
                }
            }
            // A reached target is success, so it takes precedence over a requested stop.
            if reaches_target(target, hypervolume) {
                status = PopulationStop::ObjectiveThreshold;
                break;
            }
            if stopped {
                status = PopulationStop::Stopped;
                break;
            }
            if stall >= options.max_stall_iterations && !archive.is_empty() {
                status = PopulationStop::ArchiveStall;
                break;
            }
        }
    }
    let pareto_designs = archive_designs(&archive, d);
    let pareto_objectives = archive_objectives(&archive, calls.expected.unwrap_or(0));
    let feasible = !archive.is_empty();
    let solver_status = status;
    if calls.ledger.exhausted() {
        status = PopulationStop::MaxEvaluations;
    }
    Ok(ParetoResult {
        solver_status,
        counts: calls.ledger.counts(),
        qualification_available: initial_count > 0,
        planned_initial_population: options.retain_populations.then_some(initial_plan),
        pareto_designs,
        pareto_objectives,
        objective_count: calls.expected,
        status,
        success: feasible
            && matches!(
                status,
                PopulationStop::ArchiveStall
                    | PopulationStop::FixedBounds
                    | PopulationStop::ObjectiveThreshold
            ),
        feasible,
        n_iterations: completed,
        evaluations: calls.ledger.counts().objective,
        invalid_evaluations: calls.invalid,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        initial_population: options.retain_populations.then_some(initial_state),
        final_population: options.retain_populations.then_some(state),
        history: history.into(),
        final_hypervolume: hypervolume,
        hypervolume_target: options.hypervolume_target.clone(),
        initial_rng_state,
    })
}

/// Return the hypervolume of archive objective rows for a target, with the options of the search.
/// Return None when the value is unavailable, for example on overflow. An empty archive gives zero.
/// Callers test for a target first, so a run without a target builds no objective matrix.
/// Errors: the reference point width differs from the objective count. The searches check this
/// width already at their first evaluated objective vector.
fn target_hypervolume(
    objectives: &Array2<f64>,
    target: &HypervolumeTarget,
    options: &HypervolumeOptions,
) -> Result<Option<f64>> {
    if objectives.nrows() == 0 {
        return Ok(Some(0.0));
    }
    if target.reference_point.len() != objectives.ncols() {
        return input_error("hypervolume reference point needs one value per objective");
    }
    pareto_hypervolume_with_options(objectives.view(), target.reference_point.view(), options)
}

/// Return whether an available hypervolume reaches the target. An unavailable value never does.
fn reaches_target(target: Option<&HypervolumeTarget>, hypervolume: Option<f64>) -> bool {
    target.is_some_and(|target| hypervolume.is_some_and(|value| value >= target.target))
}

/// Return the objective rows of a physical archive, one row per candidate with a finite vector.
fn physical_archive_objectives(archive: &[FeasibleParetoCandidate]) -> Array2<f64> {
    let rows: Vec<&Array1<f64>> = archive
        .iter()
        .filter_map(|candidate| candidate.objectives.as_ref())
        .collect();
    let width = rows.first().map_or(0, |row| row.len());
    Array2::from_shape_fn((rows.len(), width), |(i, j)| rows[i][j])
}

/// Return one nondominance flag per finite objective row for minimization.
///
/// Accept a sample-major matrix with at least one objective column and finite entries.
/// Require finite nonnegative tolerance. A row dominates another only when every value is no worse
/// and one value improves beyond tolerance. Equal rows remain nondominated. Zero rows return empty.
/// Exact weak comparisons keep the relation acyclic. Tolerance controls significant improvement.
pub fn nondominated_mask(objectives: ArrayView2<'_, f64>, tolerance: f64) -> Result<Array1<bool>> {
    nonnegative(tolerance, "dominance tolerance")?;
    if objectives.ncols() == 0 || objectives.iter().any(|x| !x.is_finite()) {
        return input_error(
            "nondominated_mask requires finite rows and at least one objective column",
        );
    }
    Ok(Array1::from_iter((0..objectives.nrows()).map(|i| {
        !(0..objectives.nrows())
            .any(|j| j != i && dominates(objectives.row(j), objectives.row(i), tolerance))
    })))
}

/// Count vector callback invocations and enforce stable response width and finite-value policy.
struct MultiobjectiveCalls<'a> {
    ledger: EvaluationLedger,
    reservation: Option<EvaluationReservation>,
    reserved_rows: usize,
    objective: &'a mut dyn MultiObjective,
    expected: Option<usize>,
    /// Width of the hypervolume reference point, or None without a target.
    reference_width: Option<usize>,
    evaluations: usize,
    invalid: usize,
    policy: InvalidObjectivePolicy,
}

/// Return an input error when a hypervolume reference point does not have one value per objective.
///
/// Inputs: the reference width, or None without a target, and the objective count of the first
/// evaluated vector. `HypervolumeTarget::validate` cannot know that count, so the Pareto searches
/// call this check at their first evaluated objective vector, whatever the archive holds.
fn check_reference_width(reference_width: Option<usize>, objectives: usize) -> Result<()> {
    if reference_width.is_some_and(|width| width != objectives) {
        return input_error("hypervolume reference point needs one value per objective");
    }
    Ok(())
}

impl MultiobjectiveCalls<'_> {
    /// Admit all objective rows of the next complete vector-objective batch.
    fn reserve_batch(&mut self, count: usize, limit: Option<usize>) -> bool {
        if self.ledger.exhausted() || count > rows_left(limit, self.ledger.counts().total()) {
            return false;
        }
        match self.ledger.reserve(count, 0) {
            Ok(reservation) => {
                self.reservation = Some(reservation);
                self.reserved_rows = count;
                true
            }
            Err(_) => false,
        }
    }

    /// Evaluate one admitted design and return its finite objective vector or an explicit invalid marker.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>> {
        if self.reserved_rows == 0 {
            return input_error("vector objective batch was not admitted");
        }
        self.reservation
            .as_mut()
            .expect("vector objective batch was reserved")
            .begin_objective(1)?;
        self.reserved_rows -= 1;
        self.evaluations = self.ledger.counts().objective;
        let evaluated = self.objective.evaluate(point);
        self.evaluations = self.ledger.counts().objective;
        self.accept(evaluated?)
    }

    /// Evaluate every row of one admitted batch and return one observation per row.
    ///
    /// By default each row is one `evaluate` call, and the first error stops the later rows.
    /// A vector objective that accepts row batches receives the whole nonempty matrix in one
    /// call, which is one counted objective batch. `accept` then checks each row in order.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<Option<Array1<f64>>>> {
        if !self.objective.accepts_row_batches() || points.nrows() == 0 {
            return points
                .rows()
                .into_iter()
                .map(|row| self.evaluate(row))
                .collect();
        }
        if points.nrows() > self.reserved_rows {
            return input_error("vector objective batch was not admitted");
        }
        let evaluated = multiobjective_channel(
            self.objective,
            points,
            self.reservation
                .as_mut()
                .expect("vector objective batch was reserved"),
        );
        self.reserved_rows -= points.nrows();
        self.evaluations = self.ledger.counts().objective;
        evaluated?
            .into_iter()
            .map(|value| self.accept(value))
            .collect()
    }

    /// Check the width of one returned objective vector and apply the nonfinite policy.
    /// Return the finite vector, or None for a rejected nonfinite vector under `Reject`.
    ///
    /// The first vector fixes the objective count. A hypervolume reference point of another
    /// width is then an input error at once, so a wrong target costs one objective call.
    fn accept(&mut self, value: Array1<f64>) -> Result<Option<Array1<f64>>> {
        if value.len() < 2 || self.expected.is_some_and(|count| count != value.len()) {
            return Err(DesignOptError::Evaluation(
                "Pareto objective must return at least two columns with a constant vector length"
                    .into(),
            ));
        }
        if self.expected.is_none() {
            check_reference_width(self.reference_width, value.len())?;
        }
        self.expected = Some(value.len());
        if value.iter().any(|x| !x.is_finite()) {
            if self.policy != InvalidObjectivePolicy::Reject {
                return Err(DesignOptError::Evaluation("Pareto objective must return finite values; use Reject to mark nonfinite vectors invalid".into()));
            }
            self.invalid += 1;
            return Ok(None);
        }
        Ok(Some(value))
    }
}

/// Test exact weak minimization dominance with one strict improvement exceeding tolerance.
fn dominates(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, tolerance: f64) -> bool {
    a.iter().zip(b).all(|(a, b)| a <= b) && a.iter().zip(b).any(|(a, b)| a < &(b - tolerance))
}

/// Rank finite rows through their lexicographically earlier dominators, then compute front crowding.
/// Invalid observations (None) rank after all finite fronts and receive zero crowding.
/// Inputs: one finite objective vector or None per row, and the nonnegative dominance tolerance.
/// Output: one rank and one crowding distance per row. Errors: a front span overflows.
fn rank_and_crowding(
    values: &[Option<&Array1<f64>>],
    tolerance: f64,
) -> Result<(Vec<usize>, Vec<f64>)> {
    let order = lexicographic_order(values);
    let mut ranks = vec![0usize; values.len()];
    let mut max_rank = 0;
    for position in 0..order.len() {
        let i = order[position];
        for &j in &order[..position] {
            if dominates(
                values[j].unwrap().view(),
                values[i].unwrap().view(),
                tolerance,
            ) {
                ranks[i] = ranks[i].max(ranks[j] + 1);
            }
        }
        max_rank = max_rank.max(ranks[i]);
    }
    for i in 0..values.len() {
        if values[i].is_none() {
            ranks[i] = max_rank + 1;
        }
    }
    let crowding = front_crowding(values, &order, &ranks)?;
    Ok((ranks, crowding))
}

/// Return the indices of the finite rows in lexicographic objective order.
/// The sort is stable, so equal rows keep their input order. A dominator of a row is
/// lexicographically smaller than that row, so it comes first in this order.
fn lexicographic_order(values: &[Option<&Array1<f64>>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).filter(|&i| values[i].is_some()).collect();
    order.sort_by(|&a, &b| {
        values[a]
            .unwrap()
            .iter()
            .zip(values[b].unwrap())
            .find_map(|(a, b)| {
                // Signed zeros compare equally, as they do in the weak-dominance relation.
                let comparison = a.partial_cmp(b).unwrap();
                (comparison != std::cmp::Ordering::Equal).then_some(comparison)
            })
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order
}

/// Return the crowding distance of every finite row within its front, and zero for invalid rows.
/// Inputs: the rows, the finite rows in `lexicographic_order`, and one rank per row. Each front
/// holds the finite rows of one rank in that order. Errors: a front span overflows.
fn front_crowding(
    values: &[Option<&Array1<f64>>],
    order: &[usize],
    ranks: &[usize],
) -> Result<Vec<f64>> {
    let max_rank = order.iter().map(|&i| ranks[i]).max().unwrap_or(0);
    let mut crowding = vec![0.0; values.len()];
    for rank in 0..=max_rank {
        let indices: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| ranks[i] == rank)
            .collect();
        let front: Vec<&Array1<f64>> = indices.iter().map(|&i| values[i].unwrap()).collect();
        let distances = crowding_distances(&front)?;
        for (&i, distance) in indices.iter().zip(distances) {
            crowding[i] = distance;
        }
    }
    Ok(crowding)
}

/// Compute normalized neighboring objective gaps within one finite nondominated front.
/// Boundary rows receive infinite distance. Reject overflowing raw spans, then scale accepted arithmetic.
fn crowding_distances(values: &[&Array1<f64>]) -> Result<Vec<f64>> {
    let count = values.len();
    if count <= 2 {
        return Ok(vec![f64::INFINITY; count]);
    }
    let mut distances = vec![0.0; count];
    for (column, _) in values[0].iter().enumerate() {
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| values[a][column].total_cmp(&values[b][column]));
        distances[order[0]] = f64::INFINITY;
        distances[order[count - 1]] = f64::INFINITY;
        let low = values[order[0]][column];
        let high = values[order[count - 1]][column];
        if !(high - low).is_finite() {
            return Err(DesignOptError::Numerical(format!(
                "Pareto objective span of column {column} exceeds the finite f64 range; rescale the objectives"
            )));
        }
        let scale = low.abs().max(high.abs());
        if scale == 0.0 || low == high {
            continue;
        }
        let span = high / scale - low / scale;
        for position in 1..count - 1 {
            distances[order[position]] += (values[order[position + 1]][column] / scale
                - values[order[position - 1]][column] / scale)
                / span;
        }
    }
    Ok(distances)
}

/// Select the better of two uniformly drawn members by front rank, then decreasing crowding.
fn pareto_tournament(ranks: &[usize], crowding: &[f64], rng: &mut impl Rng) -> usize {
    let a = rng.random_range(0..ranks.len());
    let b = rng.random_range(0..ranks.len());
    if ranks[a] < ranks[b] || (ranks[a] == ranks[b] && crowding[a] >= crowding[b]) {
        a
    } else {
        b
    }
}

/// Report which rows one archive merge removed and added.
///
/// The archive change and the hypervolume reuse read this report instead of a copy of the
/// archive before the merge.
struct ArchiveUpdate {
    /// Objective vectors of the rows that were in the archive before the merge and are gone after it.
    removed: Vec<Array1<f64>>,
    /// Final archive indices of the rows that the merge added and that are still present.
    inserted: Vec<usize>,
    /// Whether the merge added any row, also a row that a later child or the cap removed again.
    /// A row leaves only after another row enters, and the cap acts only above its limit, so a
    /// merge without an addition keeps the same rows in the same order.
    added: bool,
}

/// Merge finite observations into the archive, remove exact duplicate pairs, and apply any crowding cap.
///
/// Inputs: the archive of design and objective rows, the evaluated rows, the nonnegative dominance
/// tolerance, and an optional positive row cap. Output: the rows that the merge removed and added.
/// Errors: the crowding span of a capped archive overflows.
fn merge_archive(
    archive: &mut Vec<(Array1<f64>, Array1<f64>)>,
    population: &MultiobjectivePopulation,
    tolerance: f64,
    limit: Option<usize>,
) -> Result<ArchiveUpdate> {
    // Rows `..old` were in the archive before this merge. Removal keeps the order, and new rows
    // enter at the end, so the earlier rows always stay in front of the new ones.
    let mut old = archive.len();
    let mut removed = Vec::new();
    let mut added = false;
    for (row, value) in population.objectives.iter().enumerate() {
        let Some(value) = value else {
            continue;
        };
        let point = population.points.row(row);
        if archive.iter().any(|(x, y)| {
            (x.view() == point && y == value) || dominates(y.view(), value.view(), tolerance)
        }) {
            continue;
        }
        // Remove the rows that the new row dominates. Keep the objectives of the earlier rows.
        let dominated =
            |(_, y): &mut (Array1<f64>, Array1<f64>)| dominates(value.view(), y.view(), tolerance);
        let before = archive.len();
        removed.extend(archive.extract_if(..old, dominated).map(|(_, y)| y));
        old -= before - archive.len();
        archive.extract_if(old.., dominated).for_each(drop);
        archive.push((point.to_owned(), value.clone()));
        added = true;
    }
    let inserted = cap_archive(archive, limit, old, &mut removed, |(_, y)| y, |(_, y)| y)?;
    Ok(ArchiveUpdate {
        removed,
        inserted,
        added,
    })
}

/// Apply an optional archive cap: keep the `limit` rows with the largest crowding distance.
///
/// Inputs: the merged archive, the optional cap, the count `old` of leading rows that were in the
/// archive before the merge, the list of removed objective vectors, and two accessors that borrow
/// or take the objective vector of a row. The cap moves the objectives of each earlier row that it
/// drops into `removed`. Output: the final indices of the kept rows at or after `old`.
/// Errors: the crowding span overflows.
fn cap_archive<T>(
    archive: &mut Vec<T>,
    limit: Option<usize>,
    old: usize,
    removed: &mut Vec<Array1<f64>>,
    objectives: impl Fn(&T) -> &Array1<f64>,
    into_objectives: impl Fn(T) -> Array1<f64>,
) -> Result<Vec<usize>> {
    let Some(limit) = limit.filter(|&limit| archive.len() > limit) else {
        return Ok((old..archive.len()).collect());
    };
    let values: Vec<&Array1<f64>> = archive.iter().map(&objectives).collect();
    let crowding = crowding_distances(&values)?;
    let mut order: Vec<usize> = (0..archive.len()).collect();
    order.sort_by(|&a, &b| crowding[b].total_cmp(&crowding[a]));
    let mut rows: Vec<Option<T>> = archive.drain(..).map(Some).collect();
    let mut inserted = Vec::new();
    for &index in &order[..limit] {
        if index >= old {
            inserted.push(archive.len());
        }
        archive.push(
            rows[index]
                .take()
                .expect("each archive row is kept at most once"),
        );
    }
    removed.extend(rows.into_iter().take(old).flatten().map(into_objectives));
    Ok(inserted)
}

/// Return the symmetric raw-objective Hausdorff distance between the archive before and after one
/// merge, or infinity for different or empty archive sizes.
///
/// Inputs: the archive size before the merge, the merge report, and the final archive with an
/// accessor for the objective vector of a row. Output: a nonnegative distance, or infinity.
///
/// The distance is the largest distance from a row of one archive to the nearest row of the other
/// archive, in both directions. A row that is present before and after the merge has distance
/// zero to itself, so it raises neither largest distance. Only a removed row (forward term, to the
/// final rows) and an inserted row (reverse term, to the previous rows) can raise it. The previous
/// rows are the kept rows and the removed rows. Without a changed row the change is zero.
/// Distances are nonnegative and never NaN for finite objectives, so the largest distance over the
/// changed rows equals the largest distance over all rows.
/// Use repeated hypot so large finite distances do not overflow during intermediate squaring.
fn archive_change<T>(
    previous_size: usize,
    update: &ArchiveUpdate,
    current: &[T],
    objectives: impl Fn(&T) -> &Array1<f64>,
) -> f64 {
    if previous_size == 0 || previous_size != current.len() {
        return f64::INFINITY;
    }
    let distance = |a: &Array1<f64>, b: &Array1<f64>| {
        a.iter()
            .zip(b)
            .fold(0.0f64, |norm, (a, b)| norm.hypot(a - b))
    };
    let forward = update
        .removed
        .iter()
        .map(|a| {
            current
                .iter()
                .map(|b| distance(a, objectives(b)))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max);
    if update.inserted.is_empty() {
        return forward;
    }
    let mut is_inserted = vec![false; current.len()];
    for &index in &update.inserted {
        is_inserted[index] = true;
    }
    let reverse = update
        .inserted
        .iter()
        .map(|&index| {
            let a = objectives(&current[index]);
            current
                .iter()
                .zip(&is_inserted)
                .filter(|(_, inserted)| !**inserted)
                .map(|(b, _)| objectives(b))
                .chain(&update.removed)
                .map(|b| distance(a, b))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max);
    forward.max(reverse)
}

/// Copy the archive designs into a row-major matrix, preserving the archive order.
fn archive_designs(archive: &[(Array1<f64>, Array1<f64>)], dimension: usize) -> Array2<f64> {
    Array2::from_shape_fn((archive.len(), dimension), |(i, j)| archive[i].0[j])
}

/// Copy the archive objective vectors into a row-major matrix, preserving the archive order.
fn archive_objectives(
    archive: &[(Array1<f64>, Array1<f64>)],
    objective_count: usize,
) -> Array2<f64> {
    Array2::from_shape_fn((archive.len(), objective_count), |(i, j)| archive[i].1[j])
}

/// Group adjacent sorted Pareto violations into dense ranks without changing feasibility.
#[derive(Clone, Copy, Debug)]
pub enum ParetoViolationTies {
    /// Share a rank only for equal represented violations.
    Exact,
    /// Share a rank when abs(next-previous) <= absolute + relative*abs(previous).
    /// Scale the comparison to avoid norm-product overflow. These are ranking tolerances only.
    Relative { relative: f64, absolute: f64 },
}

impl Default for ParetoViolationTies {
    fn default() -> Self {
        Self::Relative {
            relative: 1e-5,
            absolute: 1e-8,
        }
    }
}

/// Bind vector objectives, a finite box, optional original residual constraints, and integer indices.
/// All objectives are minimized. No scalar penalty replaces physical residuals.
pub struct ParetoProblem<'model, 'constraint> {
    /// Mutable vector objective. Each observation has the same length, at least two.
    pub objective: &'model mut dyn MultiObjective,
    /// Original finite inclusive box.
    pub bounds: &'model DesignBox,
    /// Optional residual callback with original per-residual physical tolerances.
    pub constraints: Option<&'model mut NonlinearConstraints<'constraint>>,
    /// Distinct zero-based integer-coordinate indices.
    pub integer_variables: Vec<usize>,
    /// Infeasible-rank grouping. Defaults match NumPy isclose's relative/absolute tolerances.
    pub violation_ties: ParetoViolationTies,
    /// Check the constraints of every archive row again after the search. Default: true.
    ///
    /// With constraints, the final check costs one constraint call per archive row and can reject
    /// a row that a stateful or noisy constraint callback accepted during the search. When false,
    /// the result returns the observed archive with its search residuals: no final constraint
    /// call, `archive_verification_complete` is false, `verify_final_archive` in the result is
    /// false, and `final_hypervolume` is the last search value, not a value of checked rows.
    /// Success then rests on the search observations alone. Tradeoff: it saves the archive size
    /// in constraint calls, and loses the independent second check. Without constraints, there is
    /// nothing to check and the setting has no effect.
    pub verify_final_archive: bool,
}

impl<'model, 'constraint> ParetoProblem<'model, 'constraint> {
    /// Bind vector objectives and bounds without constraints or integer coordinates.
    pub fn new(objective: &'model mut dyn MultiObjective, bounds: &'model DesignBox) -> Self {
        Self {
            objective,
            bounds,
            constraints: None,
            integer_variables: Vec::new(),
            violation_ties: ParetoViolationTies::default(),
            verify_final_archive: true,
        }
    }
}

/// Retain one projected vector observation and its original physical evidence.
#[derive(Clone, Debug)]
pub struct FeasibleParetoCandidate {
    /// Finite projected design.
    pub point: Array1<f64>,
    /// Finite original vector, or None for an invoked invalid vector under Reject, or for an
    /// objective that `objective_skipped` reports as not invoked.
    pub objectives: Option<Array1<f64>>,
    /// True when `InfeasibleObjectiveEvaluation::Skip` skipped the vector objective at this design,
    /// because a residual violated its tolerance. False whenever the objective was invoked.
    pub objective_skipped: bool,
    /// Original inequality and equality residuals at this point.
    pub residuals: ConstraintResiduals,
    /// Whether the point satisfies the box and declared integer restrictions.
    pub domain_feasible: bool,
    /// Whether domain and original residual tolerances are satisfied, independent of objective validity.
    pub physically_feasible: bool,
    /// Maximum raw residual violation before tolerances.
    pub raw_violation: f64,
    /// Largest tolerance-adjusted excess, or explicit infinity for a rejecting residual.
    pub violation: f64,
}

/// Inspect one completed constrained/integer Pareto generation.
#[derive(Clone, Debug)]
pub struct FeasibleParetoIteration {
    /// One-based completed generation count.
    pub iteration: usize,
    /// Actual separate callback counts.
    pub counts: EvaluationCounts,
    /// Nonfinite vector observations under Reject.
    pub invalid_objectives: usize,
    /// Symmetric nearest-neighbor objective-archive distance; infinity means empty or resized fronts.
    pub front_change: f64,
    /// Successive archive changes within front_tolerance.
    pub stall_iterations: usize,
    /// Observed archive hypervolume after this generation. None without a target, or when it overflows.
    pub hypervolume: Option<f64>,
    /// Optional observed feasible archive. Final independent verification occurs after search.
    pub archive: Option<Vec<FeasibleParetoCandidate>>,
    /// Optional fully evaluated survivor population.
    pub population: Option<Vec<FeasibleParetoCandidate>>,
    /// Optional children made and evaluated in this generation, in generation order: the
    /// clipped and projected designs with their raw objective vectors and residual evidence.
    /// Present when `history.populations` is true, as DesignOptPy `offspring` and
    /// `offspring_objectives` are. Each retained record adds `offspring_size` candidates of
    /// memory; `history.populations = false` drops them together with the survivor snapshots.
    pub offspring: Option<Vec<FeasibleParetoCandidate>>,
    /// Optional combined-population front/violation ranks, aligned with survivors.
    pub selection_ranks: Option<Vec<usize>>,
    /// Optional combined-front crowding distances, aligned with survivors.
    pub selection_crowding: Option<Vec<f64>>,
    /// Elapsed wall-clock seconds.
    pub elapsed_seconds: f64,
}

/// Return true after a completed generation to stop without claiming convergence.
pub type FeasibleParetoProgressCallback<'a> = dyn FnMut(&FeasibleParetoIteration) -> bool + 'a;

/// Return observed tradeoffs, independent final constraint checks, and exact physical work evidence.
#[derive(Clone, Debug)]
pub struct FeasibleParetoResult {
    /// Planned projected initial designs, retained independently from evaluated rows.
    pub planned_initial_population: Option<Array2<f64>>,
    /// False means the initial or required final observation was unavailable.
    pub qualification_available: bool,
    /// Finite feasible archive after independent final residual checks. Unverified rows are omitted.
    pub archive: Vec<FeasibleParetoCandidate>,
    /// Archive before final verification, retained even if its complete verification cannot fit the cap.
    pub observed_archive: Vec<FeasibleParetoCandidate>,
    /// True when every observed archive row received the requested independent final physical check.
    /// False when the check did not fit a budget, or when constraints exist and
    /// `verify_final_archive` is false.
    pub archive_verification_complete: bool,
    /// The `verify_final_archive` setting of the problem. False means that the archive rows carry
    /// only their search residuals and that `final_hypervolume` was not computed again.
    pub verify_final_archive: bool,
    /// Observed archive rows rejected by final residual checks, with their new original residuals.
    pub verification_rejections: Vec<FeasibleParetoCandidate>,
    /// True when independently qualified archive rows remain.
    pub feasible: bool,
    /// Largest raw residual excess (tolerance zero) over the returned `archive` rows: the maximum
    /// of their `raw_violation`, in residual units. The archive holds only verified feasible rows,
    /// so with one shared tolerance `t` the value is at most `t`. `None` for an empty archive or
    /// unavailable qualification. DesignOptPy has the same result field.
    pub constraint_violation: Option<f64>,
    /// Archive-stall or fixed-domain stop, or a hypervolume target that the checked archive still
    /// reaches, with a nonempty independently qualified finite archive. Without the final check
    /// (`verify_final_archive` false), the search observations alone qualify the archive.
    pub success: bool,
    /// Stop reason. Final residual-budget exhaustion overrides search termination.
    pub status: FeasiblePopulationStop,
    /// Reason search ended before final verification.
    pub solver_status: FeasiblePopulationStop,
    /// Vector length, or None if no objective callback fit the budgets.
    pub objective_count: Option<usize>,
    /// Actual objective and residual calls, including final residual-only verification.
    pub counts: EvaluationCounts,
    /// Nonfinite objective vectors retained under Reject.
    pub invalid_objectives: usize,
    /// Designs that reused the stored observation of an equal design under `reuse_equal_designs`,
    /// without a callback. Zero when the option is off.
    pub reused_evaluations: usize,
    /// Lowest-violation observation, including feasible zero-violation records.
    pub best_violation: Option<FeasibleParetoCandidate>,
    /// Lowest-violation physically infeasible observation, retained after feasibility is found.
    pub best_infeasible: Option<FeasibleParetoCandidate>,
    /// Completed offspring generations.
    pub n_iterations: usize,
    /// Original finite box.
    pub bounds: DesignBox,
    /// Declared integer-coordinate indices.
    pub integer_variables: Vec<usize>,
    /// Original per-residual tolerances, when constraints were declared.
    pub constraint_tolerances: Option<ConstraintTolerances>,
    /// Applied integer rounding policy.
    pub integer_projection: IntegerProjection,
    /// Infeasible-rank grouping used during search. It does not change physical tolerances.
    pub violation_ties: ParetoViolationTies,
    /// Optional evaluated initialization population, empty when complete initialization is denied.
    pub initial_population: Option<Vec<FeasibleParetoCandidate>>,
    /// Optional evaluated final survivors.
    pub final_population: Option<Vec<FeasibleParetoCandidate>>,
    /// Optional retained generation diagnostics.
    pub history: Vec<FeasibleParetoIteration>,
    /// Total elapsed wall-clock seconds.
    pub elapsed_seconds: f64,
    /// Hypervolume of the independently checked archive. None without a target, or when it overflows.
    /// A final check that removes rows can lower it below the hypervolume that stopped the search.
    pub final_hypervolume: Option<f64>,
    /// The requested hypervolume target: reference point and target value. None without a target.
    pub hypervolume_target: Option<HypervolumeTarget>,
    /// Copy of the generator before the first draw of this run, when the generator is a
    /// `ChaCha8Rng`. Passing a clone of it as the generator, with the same inputs, options, and
    /// deterministic callbacks, repeats the run. `None` for another generator type. Native seeds do
    /// not reproduce NumPy samples.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Approximate constrained mixed-domain tradeoffs using feasible-first ranks and objective crowding.
/// Inputs use ParetoProblem, existing Pareto options, explicit randomness, and physical domain policies.
/// Return original vector/residual evidence with separate hard callback caps and optional diagnostics.
/// Project before both callbacks. By default, recheck every returned archive row's original physical
/// constraints; `ParetoProblem::verify_final_archive` can skip this final check.
/// Pareto search ranks feasible first only: `ConstraintSelection::ScalarMerit` is an input error,
/// and so is a merit term or a scalarizer of `feasibility.evaluation`.
pub fn pareto_search_with_domain(
    problem: &mut ParetoProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParetoSearchOptions,
    feasibility: &PopulationFeasibilityOptions,
    progress: Option<&mut FeasibleParetoProgressCallback<'_>>,
) -> Result<FeasibleParetoResult> {
    pareto_search_with_callbacks(
        problem,
        initial,
        rng,
        options,
        feasibility,
        &mut PopulationCallbacks::default(),
        progress,
    )
}

/// Run constrained mixed-domain Pareto search with optional missing-row initialization sampling.
/// Inputs and outputs follow pareto_search_with_domain. Custom scalar convergence is rejected;
/// Pareto search uses objective-front stall. Final verification never exceeds the constraint cap.
/// If the complete archive cannot be checked, retain its observed rows with unavailable qualification and no success.
#[allow(clippy::too_many_arguments)]
pub fn pareto_search_with_callbacks(
    problem: &mut ParetoProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ParetoSearchOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasibleParetoProgressCallback<'_>>,
) -> Result<FeasibleParetoResult> {
    if callbacks.velocity_sampling.is_some() {
        return input_error("velocity sampling is supported only by particle swarm");
    }
    validate_feasibility_options(feasibility, false)?;

    if callbacks.convergence.is_some() {
        return input_error(
            "Pareto search uses its archive-stall criterion, not scalar convergence callbacks",
        );
    }
    let bounds = problem.bounds;
    if let ParetoViolationTies::Relative { relative, absolute } = problem.violation_ties {
        nonnegative(relative, "Pareto violation relative rank tolerance")?;
        nonnegative(absolute, "Pareto violation absolute rank tolerance")?;
    }
    validate_widths(bounds)?;
    validate_history(&options.history)?;
    validate_initial(bounds, initial, options.population_size)?;
    if options.population_size < 2
        || options.offspring_size == Some(0)
        || options.max_stall_iterations == 0
        || options.archive_size_limit == Some(0)
    {
        return input_error(
            "Pareto search requires population >= 2 and positive offspring, stall, and archive limits",
        );
    }
    probability(options.crossover_rate, "crossover_rate")?;
    probability(options.mutation_rate, "mutation_rate")?;
    nonnegative(options.mutation_scale, "mutation_scale")?;
    nonnegative(options.front_tolerance, "front_tolerance")?;
    let target = options.hypervolume_target.as_ref();
    target.map(HypervolumeTarget::validate).transpose()?;
    let domain = IntegerDomain::from_parts(
        bounds,
        &problem.integer_variables,
        feasibility.integer_projection,
    )?;
    if let Some(c) = problem.constraints.as_ref() {
        ConstraintTolerances::new(
            c.tolerances.inequality.clone(),
            c.tolerances.equality.clone(),
        )?;
    }
    let n = options.population_size;
    let d = bounds.dimension();
    let offspring_count = options.offspring_size.unwrap_or(n);
    validate_matrix_size(
        n.checked_add(offspring_count).ok_or_else(|| {
            DesignOptError::InvalidInput("combined Pareto population overflowed".into())
        })?,
        d,
    )?;
    let supplied = initial.map_or(0, |x| x.nrows());
    let initial_rng_state = copy_rng_state(&*rng);
    let planned = if let Some(sampler) = callbacks.sampling.as_mut().filter(|_| supplied < n) {
        let samples = sampler(bounds, n - supplied, rng)?;
        if samples.dim() != (n - supplied, d) || samples.iter().any(|x| !x.is_finite()) {
            return input_error("Pareto sampler must return the requested finite matrix");
        }
        let mut rows = Array2::zeros((n, d));
        if let Some(initial) = initial {
            rows.slice_axis_mut(Axis(0), Slice::from(..supplied))
                .assign(&initial);
        }
        rows.slice_axis_mut(Axis(0), Slice::from(supplied..))
            .assign(&samples);
        rows
    } else {
        initial_designs(bounds, initial, n, options.sampling, rng)?
    };
    let mut run = PhysicalParetoRun::new(options, feasibility);
    let mut state = Vec::with_capacity(n);
    let mut status = FeasiblePopulationStop::MaxIterations;
    let mut initial_plan = planned;
    for mut row in initial_plan.rows_mut() {
        let point = domain.project(row.view(), bounds)?;
        row.assign(&point);
    }
    // Reserve only the designs that need a call; equal designs reuse the first observation.
    let required = run.required_evaluations(initial_plan.rows());
    if let Some(stop) = run.reserve_batch(required, problem.constraints.is_some()) {
        status = stop;
    } else {
        // The initial rows are independent, so they form one callback batch per channel.
        state = run.evaluate_rows(problem, &domain, initial_plan.view())?;
    }
    let initial_state = state.clone();
    let mut archive = Vec::new();
    merge_physical_archive(&mut archive, &state, options)?;
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut stall = 0;
    // Test the target first, so a run without a target copies no archive rows.
    let mut hypervolume = match target {
        Some(target) => target_hypervolume(
            &physical_archive_objectives(&archive),
            target,
            &options.hypervolume_options,
        )?,
        None => None,
    };
    // Ranks of the survivors from the last combined ranking. None before the first generation.
    let mut survivor_ranks: Option<Vec<usize>> = None;
    if state.len() == n {
        if reaches_target(target, hypervolume) {
            status = FeasiblePopulationStop::ObjectiveThreshold;
        } else if domain.is_fixed(bounds) {
            status = FeasiblePopulationStop::FixedDomain;
        } else {
            for iteration in 1..=options.max_iterations {
                if let Some(stop) =
                    run.reserve_batch(offspring_count, problem.constraints.is_some())
                {
                    status = stop;
                    break;
                }
                // The survivors keep their ranks from the last combined ranking; see
                // `physical_pareto_ranking` for why they are equal.
                let (ranks, crowding) = physical_pareto_ranking(
                    &state,
                    options.front_tolerance,
                    problem.violation_ties,
                    survivor_ranks.take(),
                )?;
                let mut children = Array2::zeros((offspring_count, d));
                let mut finite = true;
                for mut row in children.rows_mut() {
                    let a = pareto_tournament(&ranks, &crowding, rng);
                    let b = pareto_tournament(&ranks, &crowding, rng);
                    row.assign(&state[a].point);
                    if rng.random::<f64>() < options.crossover_rate {
                        for j in 0..d {
                            let factor = rng.random::<f64>();
                            row[j] =
                                factor * state[a].point[j] + (1.0 - factor) * state[b].point[j];
                        }
                    }
                    for j in 0..d {
                        if rng.random::<f64>() < options.mutation_rate {
                            row[j] = (row[j]
                                + standard_normal(rng)
                                    * options.mutation_scale
                                    * (bounds.upper()[j] - bounds.lower()[j]))
                                .clamp(bounds.lower()[j], bounds.upper()[j]);
                        }
                    }
                    if row.iter().any(|x| !x.is_finite()) {
                        finite = false;
                        break;
                    }
                    let projected = domain.project(row.view(), bounds)?;
                    row.assign(&projected);
                }
                if !finite {
                    status = FeasiblePopulationStop::NumericalError;
                    break;
                }
                // The offspring are independent, so they form one callback batch per channel.
                let offspring = run.evaluate_rows(problem, &domain, children.view())?;
                let previous_size = archive.len();
                let update = merge_physical_archive(&mut archive, &offspring, options)?;
                let change = archive_change(previous_size, &update, &archive, archived_objectives);
                stall = if change <= options.front_tolerance {
                    stall + 1
                } else {
                    0
                };
                // A merge that adds no row keeps the archive row for row, so the value holds.
                if update.added
                    && let Some(target) = target
                {
                    hypervolume = target_hypervolume(
                        &physical_archive_objectives(&archive),
                        target,
                        &options.hypervolume_options,
                    )?;
                }
                // The children move into the combined population; copy them only for a record.
                let offspring_record = ((options.history.retain || progress.is_some())
                    && options.history.populations)
                    .then(|| offspring.clone());
                state.extend(offspring);
                let (ranks, crowding) = physical_pareto_ranking(
                    &state,
                    options.front_tolerance,
                    problem.violation_ties,
                    None,
                )?;
                let mut order: Vec<_> = (0..state.len()).collect();
                order.sort_by(|&a, &b| {
                    ranks[a]
                        .cmp(&ranks[b])
                        .then_with(|| crowding[b].total_cmp(&crowding[a]))
                });
                order.truncate(n);
                let selected_ranks = options
                    .history
                    .algorithm_details
                    .then(|| order.iter().map(|&i| ranks[i]).collect());
                let selected_crowding = options
                    .history
                    .algorithm_details
                    .then(|| order.iter().map(|&i| crowding[i]).collect());
                survivor_ranks = Some(order.iter().map(|&i| ranks[i]).collect());
                // The selected indices are distinct, so each survivor moves out once.
                let mut rows: Vec<Option<FeasibleParetoCandidate>> =
                    state.into_iter().map(Some).collect();
                state = order
                    .into_iter()
                    .map(|i| rows[i].take().expect("each survivor is selected once"))
                    .collect();
                completed = iteration;
                let mut stopped = false;
                if options.history.retain || progress.is_some() {
                    let record = FeasibleParetoIteration {
                        iteration,
                        counts: run.counts,
                        invalid_objectives: run.invalid,
                        front_change: change,
                        stall_iterations: stall,
                        hypervolume,
                        archive: options.history.populations.then(|| archive.clone()),
                        population: options.history.populations.then(|| state.clone()),
                        offspring: offspring_record,
                        selection_ranks: selected_ranks,
                        selection_crowding: selected_crowding,
                        elapsed_seconds: run.started.elapsed().as_secs_f64(),
                    };
                    stopped = progress.as_mut().is_some_and(|callback| callback(&record));
                    if options.history.retain {
                        retain_record(&mut history, record, &options.history, |x| x.iteration);
                    }
                }
                // A reached target is the success criterion, so it takes precedence over a requested stop.
                if reaches_target(target, hypervolume) {
                    status = FeasiblePopulationStop::ObjectiveThreshold;
                    break;
                }
                if stopped {
                    status = FeasiblePopulationStop::Stopped;
                    break;
                }
                if stall >= options.max_stall_iterations && !archive.is_empty() {
                    status = FeasiblePopulationStop::ArchiveStall;
                    break;
                }
            }
        }
    }
    let solver_status = status;
    let observed_archive = archive.clone();
    // Release the rows that the last batch reserved but did not use.
    run.reservation = None;
    // `verified` is true when the required final check, if any, covered every archive row.
    let mut verified = true;
    let mut verification_rejections = Vec::new();
    let verify = problem.verify_final_archive;
    let skipped_check = problem.constraints.is_some() && !verify;
    if let Some(constraints) = problem.constraints.as_mut().filter(|_| verify) {
        let final_reservation = run.ledger.reserve(0, archive.len());
        if final_reservation.is_err()
            || archive.len() > rows_left(options.max_evaluations, run.ledger.counts().total())
            || archive.len()
                > rows_left(
                    feasibility.max_constraint_evaluations,
                    run.counts.constraints,
                )
        {
            status = if final_reservation.is_err()
                || archive.len() > rows_left(options.max_evaluations, run.ledger.counts().total())
            {
                FeasiblePopulationStop::MaxTotalEvaluations
            } else {
                FeasiblePopulationStop::MaxConstraintEvaluations
            };
            verified = false;
        } else if let Ok(mut reservation) = final_reservation {
            let mut checked = Vec::new();
            for mut candidate in archive {
                reservation.begin_constraints(1)?;
                run.counts = run.ledger.counts();
                let residuals = constraints.evaluate(candidate.point.view())?;
                let physical = residuals.feasible(&constraints.tolerances)?;
                candidate.violation = physical_violation(&residuals, &constraints.tolerances);
                candidate.raw_violation = residuals.violation();
                candidate.residuals = residuals;
                candidate.domain_feasible = domain.contains(candidate.point.view(), bounds);
                candidate.physically_feasible = physical && candidate.domain_feasible;
                if candidate.physically_feasible {
                    checked.push(candidate);
                } else {
                    if run
                        .best_infeasible
                        .as_ref()
                        .is_none_or(|old| pareto_violation_order(&candidate, old).is_lt())
                    {
                        run.best_infeasible = Some(candidate.clone());
                    }
                    verification_rejections.push(candidate);
                }
            }
            archive = checked;
        }
    }
    if run.ledger.exhausted() {
        status = FeasiblePopulationStop::MaxTotalEvaluations;
    }
    let feasible = !archive.is_empty();
    // Recompute the target measure on the checked archive. Removed rows can lower it. Without a
    // rejection, or without a final check, the archive holds the rows of the search archive in the
    // same order, and the last search value is the value of this archive.
    let final_hypervolume = match target {
        Some(_) if verified && verification_rejections.is_empty() => hypervolume,
        Some(target) if verified => target_hypervolume(
            &physical_archive_objectives(&archive),
            target,
            &options.hypervolume_options,
        )?,
        _ => None,
    };
    let target_holds = status != FeasiblePopulationStop::ObjectiveThreshold
        || reaches_target(target, final_hypervolume);
    let qualification_available = verified && !state.is_empty();
    // The archive holds only the rows that passed the final check, as the DesignOptPy archive does.
    let constraint_violation = archive
        .iter()
        .map(|row| row.raw_violation)
        .reduce(f64::max)
        .filter(|_| qualification_available);
    Ok(FeasibleParetoResult {
        qualification_available,
        planned_initial_population: options.retain_populations.then_some(initial_plan),
        feasible,
        constraint_violation,
        success: feasible
            && verified
            && target_holds
            && matches!(
                status,
                FeasiblePopulationStop::ArchiveStall
                    | FeasiblePopulationStop::FixedDomain
                    | FeasiblePopulationStop::ObjectiveThreshold
            ),
        status,
        solver_status,
        archive,
        observed_archive,
        archive_verification_complete: verified && !skipped_check,
        verify_final_archive: verify,
        verification_rejections,
        objective_count: run.expected,
        counts: run.ledger.counts(),
        invalid_objectives: run.invalid,
        reused_evaluations: run.reused,
        best_violation: run.best_violation,
        best_infeasible: run.best_infeasible,
        n_iterations: completed,
        bounds: bounds.clone(),
        integer_variables: problem.integer_variables.clone(),
        constraint_tolerances: problem.constraints.as_ref().map(|c| c.tolerances.clone()),
        integer_projection: feasibility.integer_projection,
        violation_ties: problem.violation_ties,
        initial_population: options.retain_populations.then_some(initial_state),
        final_population: options.retain_populations.then_some(state),
        history: history.into(),
        elapsed_seconds: run.started.elapsed().as_secs_f64(),
        final_hypervolume,
        hypervolume_target: options.hypervolume_target.clone(),
        initial_rng_state,
    })
}

/// Account original physical/vector work without scalarization or hidden final objective probes.
struct PhysicalParetoRun<'a> {
    ledger: EvaluationLedger,
    reservation: Option<EvaluationReservation>,
    reserved_rows: usize,
    options: &'a ParetoSearchOptions,
    feasibility: &'a PopulationFeasibilityOptions,
    counts: EvaluationCounts,
    expected: Option<usize>,
    invalid: usize,
    best_violation: Option<FeasibleParetoCandidate>,
    best_infeasible: Option<FeasibleParetoCandidate>,
    started: Instant,
    /// Evaluated candidates by exact design key. Present only under `reuse_equal_designs`.
    observations: Option<HashMap<Vec<u64>, FeasibleParetoCandidate>>,
    /// Designs that reused a stored observation without a callback.
    reused: usize,
}

impl<'a> PhysicalParetoRun<'a> {
    /// Start zero-count work for validated vector-search controls.
    fn new(
        options: &'a ParetoSearchOptions,
        feasibility: &'a PopulationFeasibilityOptions,
    ) -> Self {
        Self {
            ledger: options
                .evaluation_ledger
                .clone()
                .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default())),
            reservation: None,
            reserved_rows: 0,
            options,
            feasibility,
            counts: EvaluationCounts::default(),
            expected: None,
            invalid: 0,
            best_violation: None,
            best_infeasible: None,
            started: Instant::now(),
            observations: feasibility.reuse_equal_designs.then(HashMap::new),
            reused: 0,
        }
    }

    /// Return the number of designs that need a call: designs without a stored or earlier equal
    /// design. It is the design count when `reuse_equal_designs` is off.
    fn required_evaluations<'p>(
        &self,
        points: impl IntoIterator<Item = ArrayView1<'p, f64>>,
    ) -> usize {
        let Some(observations) = self.observations.as_ref() else {
            return points.into_iter().count();
        };
        let mut batch = std::collections::HashSet::new();
        points
            .into_iter()
            .map(owned_design_key)
            .filter(|key| !observations.contains_key(key) && batch.insert(key.clone()))
            .count()
    }
    /// Reserve complete original constraint/objective pairs independently.
    fn budget_stop(&self, count: usize, has_constraints: bool) -> Option<FeasiblePopulationStop> {
        let requested = count.checked_mul(if has_constraints { 2 } else { 1 });
        if self.ledger.exhausted()
            || requested.is_none_or(|rows| {
                rows > rows_left(self.options.max_evaluations, self.ledger.counts().total())
            })
        {
            return Some(FeasiblePopulationStop::MaxTotalEvaluations);
        }
        if has_constraints
            && count
                > rows_left(
                    self.feasibility.max_constraint_evaluations,
                    self.ledger.counts().constraints,
                )
        {
            return Some(FeasiblePopulationStop::MaxConstraintEvaluations);
        }
        None
    }

    /// Reserve a complete paired observation batch before either callback channel starts.
    fn reserve_batch(
        &mut self,
        count: usize,
        has_constraints: bool,
    ) -> Option<FeasiblePopulationStop> {
        if let Some(stop) = self.budget_stop(count, has_constraints) {
            return Some(stop);
        }
        // Release the rows that the previous batch reserved but did not use.
        self.reservation = None;
        match self
            .ledger
            .reserve(count, if has_constraints { count } else { 0 })
        {
            Ok(reservation) => {
                self.reservation = Some(reservation);
                self.reserved_rows = count;
                None
            }
            Err(_) => Some(FeasiblePopulationStop::MaxTotalEvaluations),
        }
    }

    /// Invoke the vector objective and the original constraints at one projected design.
    ///
    /// By default the objective runs first and the constraints second. Under
    /// `InfeasibleObjectiveEvaluation::Skip` the constraints run first, and the objective runs
    /// only when every residual meets its tolerance. Under `reuse_equal_designs`, an equal design
    /// that was evaluated before returns its stored candidate without a callback or a reserved row.
    fn evaluate(
        &mut self,
        problem: &mut ParetoProblem<'_, '_>,
        domain: &IntegerDomain,
        point: Array1<f64>,
    ) -> Result<FeasibleParetoCandidate> {
        let key = self
            .observations
            .as_ref()
            .map(|_| owned_design_key(point.view()));
        if let Some((observations, key)) = self.observations.as_ref().zip(key.as_ref())
            && let Some(known) = observations.get(key)
        {
            self.reused += 1;
            return Ok(known.clone());
        }
        if self.reserved_rows == 0
            && self
                .reserve_batch(1, problem.constraints.is_some())
                .is_some()
        {
            return input_error("internal Pareto reservation exceeded a callback cap");
        }
        let domain_feasible = domain.contains(point.view(), problem.bounds);
        if !domain_feasible {
            return Err(DesignOptError::Numerical(
                "Pareto proposal failed projected-domain verification".into(),
            ));
        }
        let constraints_first =
            self.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip;
        let mut values = None;
        if !constraints_first {
            self.reservation
                .as_mut()
                .expect("paired operation was reserved")
                .begin_objective(1)?;
            self.counts = self.ledger.counts();
            values = Some(problem.objective.evaluate(point.view())?);
        }
        let (residuals, physical, violation) =
            if let Some(constraints) = problem.constraints.as_mut() {
                self.reservation
                    .as_mut()
                    .expect("paired operation was reserved")
                    .begin_constraints(1)?;
                self.counts = self.ledger.counts();
                let residuals = constraints.evaluate(point.view())?;
                let feasible = residuals.feasible(&constraints.tolerances)?;
                let violation = physical_violation(&residuals, &constraints.tolerances);
                (residuals, feasible, violation)
            } else {
                (
                    ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))?,
                    true,
                    0.0,
                )
            };
        // Constraints first: the objective of a design that violates a residual is not needed.
        if constraints_first && physical {
            self.reservation
                .as_mut()
                .expect("paired operation was reserved")
                .begin_objective(1)?;
            self.counts = self.ledger.counts();
            values = Some(problem.objective.evaluate(point.view())?);
        }
        self.reserved_rows -= 1;
        self.counts = self.ledger.counts();
        self.record_candidate(
            point,
            domain_feasible,
            values,
            (residuals, physical, violation),
            key,
        )
    }

    /// Evaluate the rows of one admitted batch and return one candidate per row, in row order.
    ///
    /// The paths follow `PhysicalPopulationRun::evaluate_rows`: by default each row is one
    /// `evaluate` call. When the vector objective or the residual callback accepts row batches,
    /// the rows that need callbacks are evaluated channel by channel, in the configured order,
    /// and a row-batch callback receives its channel in one call.
    fn evaluate_rows(
        &mut self,
        problem: &mut ParetoProblem<'_, '_>,
        domain: &IntegerDomain,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<FeasibleParetoCandidate>> {
        let row_batches = problem.objective.accepts_row_batches()
            || problem
                .constraints
                .as_ref()
                .is_some_and(|constraints| constraints.accepts_row_batches());
        if !row_batches {
            return points
                .rows()
                .into_iter()
                .map(|row| self.evaluate(problem, domain, row.to_owned()))
                .collect();
        }
        let (sources, fresh) = plan_batch_rows(self.observations.as_ref(), points);
        if fresh.len() > self.reserved_rows {
            return input_error("internal Pareto reservation exceeded a callback cap");
        }
        if fresh
            .iter()
            .any(|&row| !domain.contains(points.row(row), problem.bounds))
        {
            return Err(DesignOptError::Numerical(
                "Pareto proposal failed projected-domain verification".into(),
            ));
        }
        let constraints_first =
            self.feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip;
        let objective = &mut *problem.objective;
        let (vectors, residuals) = evaluate_channels(
            points.select(Axis(0), &fresh).view(),
            problem.constraints.as_deref_mut(),
            constraints_first,
            self.reservation
                .as_mut()
                .expect("paired operation was reserved"),
            |rows, reservation| multiobjective_channel(objective, rows, reservation),
        )?;
        self.reserved_rows -= fresh.len();
        self.counts = self.ledger.counts();
        let mut built = Vec::with_capacity(fresh.len());
        for ((&row, values), residuals) in fresh.iter().zip(vectors).zip(residuals) {
            let point = points.row(row).to_owned();
            let key = self
                .observations
                .as_ref()
                .map(|_| owned_design_key(point.view()));
            built.push(self.record_candidate(point, true, values, residuals, key)?);
        }
        Ok(assemble_batch_rows(
            sources,
            built,
            self.observations.as_ref(),
            &mut self.reused,
        ))
    }

    /// Check one new objective vector and residual set, store it, and update the incumbents.
    ///
    /// `residuals` holds the residual record, its physical feasibility, and its violation.
    /// The vector must keep a stable length of at least two. A nonfinite vector is an error
    /// unless the policy rejects it. Under `reuse_equal_designs`, `key` stores the candidate.
    fn record_candidate(
        &mut self,
        point: Array1<f64>,
        domain_feasible: bool,
        values: Option<Array1<f64>>,
        residuals: CheckedResiduals,
        key: Option<Vec<u64>>,
    ) -> Result<FeasibleParetoCandidate> {
        let (residuals, physical, violation) = residuals;
        let objective_skipped = values.is_none();
        let objectives = match values {
            None => None,
            Some(values) => {
                if values.len() < 2 || self.expected.is_some_and(|n| n != values.len()) {
                    return input_error(
                        "Pareto objectives require a stable vector length of at least two",
                    );
                }
                // The first vector fixes the objective count, so a wrong reference width fails
                // here, also when no row ever enters the physically feasible archive.
                if self.expected.is_none() {
                    check_reference_width(
                        self.options
                            .hypervolume_target
                            .as_ref()
                            .map(|target| target.reference_point.len()),
                        values.len(),
                    )?;
                }
                self.expected = Some(values.len());
                if values.iter().all(|x| x.is_finite()) {
                    Some(values)
                } else {
                    if self.options.invalid_objective != InvalidObjectivePolicy::Reject {
                        return Err(DesignOptError::Evaluation(
                            "Pareto objective vector must be finite".into(),
                        ));
                    }
                    self.invalid += 1;
                    None
                }
            }
        };
        let candidate = FeasibleParetoCandidate {
            point,
            objectives,
            objective_skipped,
            domain_feasible,
            physically_feasible: physical && domain_feasible,
            raw_violation: residuals.violation(),
            residuals,
            violation,
        };
        if let Some((observations, key)) = self.observations.as_mut().zip(key) {
            observations.insert(key, candidate.clone());
        }
        if self
            .best_violation
            .as_ref()
            .is_none_or(|old| pareto_violation_order(&candidate, old).is_lt())
        {
            self.best_violation = Some(candidate.clone());
        }
        if !candidate.physically_feasible
            && self
                .best_infeasible
                .as_ref()
                .is_none_or(|old| pareto_violation_order(&candidate, old).is_lt())
        {
            self.best_infeasible = Some(candidate.clone());
        }
        Ok(candidate)
    }
}

/// Compare vector-candidate physical violation, then prefer a valid vector on exact ties.
fn pareto_violation_order(
    a: &FeasibleParetoCandidate,
    b: &FeasibleParetoCandidate,
) -> std::cmp::Ordering {
    a.violation
        .total_cmp(&b.violation)
        .then_with(|| b.objectives.is_some().cmp(&a.objectives.is_some()))
}

/// Rank physically feasible fronts before infeasible violation levels, with invalid vectors explicit.
///
/// Inputs: the candidates, the nonnegative dominance tolerance, the violation tie rule, and
/// optionally the known ranks of these candidates. Output: one rank and one crowding distance per
/// candidate; an infeasible candidate has crowding `-violation`. Errors: a front span overflows.
///
/// Known ranks: survivor selection keeps a prefix of the combined order by rank, then by crowding.
/// Every dominator of a feasible survivor has a lower rank, so it survived too, and its rank among
/// the survivors is the same. An infeasible row survives only when every feasible row survives,
/// so the first infeasible rank is the same. The infeasible survivors hold the smallest
/// violations, so their sorted violations are a prefix of the combined sorted violations, and
/// the dense ranks of that prefix are the same. With known ranks, only the crowding distances of
/// the feasible fronts are computed again, in the order of the candidates.
fn physical_pareto_ranking(
    state: &[FeasibleParetoCandidate],
    tolerance: f64,
    ties: ParetoViolationTies,
    known_ranks: Option<Vec<usize>>,
) -> Result<(Vec<usize>, Vec<f64>)> {
    let feasible: Vec<_> = state
        .iter()
        .enumerate()
        .filter_map(|(i, x)| x.physically_feasible.then_some(i))
        .collect();
    let values: Vec<Option<&Array1<f64>>> = feasible
        .iter()
        .map(|&i| state[i].objectives.as_ref())
        .collect();
    if let Some(ranks) = known_ranks {
        let local_ranks: Vec<usize> = feasible.iter().map(|&i| ranks[i]).collect();
        let local_crowding = front_crowding(&values, &lexicographic_order(&values), &local_ranks)?;
        let mut crowding: Vec<f64> = state.iter().map(|x| -x.violation).collect();
        for (j, &i) in feasible.iter().enumerate() {
            crowding[i] = local_crowding[j];
        }
        return Ok((ranks, crowding));
    }
    let (local_ranks, local_crowding) = rank_and_crowding(&values, tolerance)?;
    let mut ranks = vec![0; state.len()];
    let mut crowding = vec![0.0; state.len()];
    for (j, &i) in feasible.iter().enumerate() {
        ranks[i] = local_ranks[j];
        crowding[i] = local_crowding[j];
    }
    let next_rank = feasible
        .iter()
        .map(|&i| ranks[i])
        .max()
        .map_or(0, |r| r + 1);
    let mut infeasible: Vec<_> = (0..state.len())
        .filter(|&i| !state[i].physically_feasible)
        .collect();
    infeasible.sort_by(|&a, &b| pareto_violation_order(&state[a], &state[b]));
    let mut rank = next_rank;
    for (position, &i) in infeasible.iter().enumerate() {
        if position > 0
            && !pareto_violations_close(&state[i], &state[infeasible[position - 1]], ties)
        {
            rank += 1;
        }
        ranks[i] = rank;
        crowding[i] = -state[i].violation;
    }
    Ok((ranks, crowding))
}

/// Apply exact or NumPy-style adjacent-violation rank grouping with stable scaled magnitudes.
fn pareto_violations_close(
    a: &FeasibleParetoCandidate,
    b: &FeasibleParetoCandidate,
    ties: ParetoViolationTies,
) -> bool {
    let scale = a.violation.max(b.violation);
    if scale == 0.0 {
        return true;
    }
    if scale.is_infinite() {
        return a.violation == b.violation;
    }
    let one = a.violation / scale;
    let two = b.violation / scale;
    match ties {
        ParetoViolationTies::Exact => one == two,
        ParetoViolationTies::Relative { relative, absolute } => {
            (one - two).abs() <= absolute / scale + relative * two.abs()
        }
    }
}

/// Merge only finite physically feasible observations into a nondominated archive; retain full residuals.
///
/// Inputs: the archive, the evaluated candidates, and the Pareto options (dominance tolerance and
/// optional row cap). Output: the rows that the merge removed and added, as for `merge_archive`.
/// Errors: the crowding span of a capped archive overflows.
fn merge_physical_archive(
    archive: &mut Vec<FeasibleParetoCandidate>,
    state: &[FeasibleParetoCandidate],
    options: &ParetoSearchOptions,
) -> Result<ArchiveUpdate> {
    // Rows `..old` were in the archive before this merge; they always stay in front of new rows.
    let mut old = archive.len();
    let mut removed = Vec::new();
    let mut added = false;
    for candidate in state
        .iter()
        .filter(|x| x.physically_feasible && x.objectives.is_some())
    {
        let value = candidate.objectives.as_ref().unwrap();
        if archive.iter().any(|row| {
            archived_objectives(row) == value
                || dominates(
                    archived_objectives(row).view(),
                    value.view(),
                    options.front_tolerance,
                )
        }) {
            continue;
        }
        // Remove the rows that the new row dominates. Keep the objectives of the earlier rows.
        let dominated = |row: &mut FeasibleParetoCandidate| {
            dominates(
                value.view(),
                archived_objectives(row).view(),
                options.front_tolerance,
            )
        };
        let before = archive.len();
        removed.extend(
            archive
                .extract_if(..old, dominated)
                .map(|row| row.objectives.expect("archive rows hold finite vectors")),
        );
        old -= before - archive.len();
        archive.extract_if(old.., dominated).for_each(drop);
        archive.push(candidate.clone());
        added = true;
    }
    let inserted = cap_archive(
        archive,
        options.archive_size_limit,
        old,
        &mut removed,
        archived_objectives,
        |row| row.objectives.expect("archive rows hold finite vectors"),
    )?;
    Ok(ArchiveUpdate {
        removed,
        inserted,
        added,
    })
}

/// Return the objective vector of a physical archive row. Archive rows always hold a finite vector.
fn archived_objectives(candidate: &FeasibleParetoCandidate) -> &Array1<f64> {
    candidate
        .objectives
        .as_ref()
        .expect("archive rows hold finite vectors")
}

/// Internal scalar work state shares accounting, not algorithm decisions.
struct ScalarRun<'a> {
    ledger: EvaluationLedger,
    reservation: Option<EvaluationReservation>,
    reserved_rows: usize,
    objective: &'a mut dyn Objective,
    options: &'a PopulationOptions,
    started: Instant,
    evaluations: usize,
    invalid: usize,
    completed: usize,
    best: Option<(Array1<f64>, f64)>,
    history: VecDeque<PopulationIteration>,
    initial_plan: Option<Array2<f64>>,
    /// Generator copy taken before the first draw; the entry point sets it.
    initial_rng_state: Option<ChaCha8Rng>,
}

impl<'a> ScalarRun<'a> {
    /// Start zero-count accounting for the supplied callback and validated options.
    fn new(objective: &'a mut dyn Objective, options: &'a PopulationOptions) -> Self {
        Self {
            ledger: options
                .evaluation_ledger
                .clone()
                .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default())),
            reservation: None,
            reserved_rows: 0,
            objective,
            options,
            started: Instant::now(),
            evaluations: 0,
            invalid: 0,
            completed: 0,
            best: None,
            history: VecDeque::new(),
            initial_plan: None,
            initial_rng_state: None,
        }
    }

    /// Test whether `count` additional objective calls fit the hard remaining budget.
    fn fits(&mut self, count: usize) -> bool {
        if self.ledger.exhausted()
            || count > rows_left(self.options.max_evaluations, self.ledger.counts().total())
        {
            return false;
        }
        match self.ledger.reserve(count, 0) {
            Ok(reservation) => {
                self.reservation = Some(reservation);
                self.reserved_rows = count;
                true
            }
            Err(_) => false,
        }
    }

    /// Invoke one feasible design and record its finite incumbent or explicit invalid observation.
    /// The algorithm must reserve its complete batch with fits before using this method.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Option<f64>> {
        if self.reserved_rows == 0 && !self.fits(1) {
            return input_error("internal objective reservation exceeded the call budget");
        }
        self.reservation
            .as_mut()
            .expect("complete operation was reserved")
            .begin_objective(1)?;
        self.reserved_rows -= 1;
        self.evaluations = self.ledger.counts().objective;
        let evaluated = self.objective.evaluate(point);
        self.evaluations = self.ledger.counts().objective;
        self.accept(point, evaluated?)
    }

    /// Evaluate every row of one batch that `fits` admitted, and return one observation per row.
    ///
    /// The rows are independent designs, such as one generation. By default each row is one
    /// `evaluate` call, and the first error stops the later rows. An objective that accepts row
    /// batches receives the whole nonempty matrix in one call, which is one counted objective
    /// batch. Either way, `accept` classifies the values and updates the incumbent in row order,
    /// so a deterministic model gives the same observations on both paths.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<Option<f64>>> {
        if !self.objective.accepts_row_batches() || points.nrows() == 0 {
            return points
                .rows()
                .into_iter()
                .map(|row| self.evaluate(row))
                .collect();
        }
        if points.nrows() > self.reserved_rows {
            return input_error("internal objective reservation exceeded the call budget");
        }
        let evaluated = call_objective_rows(
            self.objective,
            points,
            self.reservation
                .as_mut()
                .expect("complete operation was reserved"),
        );
        self.reserved_rows -= points.nrows();
        self.evaluations = self.ledger.counts().objective;
        let values = evaluated?;
        points
            .rows()
            .into_iter()
            .zip(values)
            .map(|(row, value)| self.accept(row, value))
            .collect()
    }

    /// Classify one returned objective value and keep the best finite observation.
    ///
    /// Return the finite value, an accepted positive-infinite merit, or None for a rejected
    /// nonfinite value. A nonfinite value that the policy does not accept is an evaluation error.
    fn accept(&mut self, point: ArrayView1<'_, f64>, value: f64) -> Result<Option<f64>> {
        if !value.is_finite() {
            if self.options.invalid_objective != InvalidObjectivePolicy::Reject
                && !(self.options.invalid_objective == InvalidObjectivePolicy::PositiveInfinity
                    && value == f64::INFINITY)
            {
                return Err(DesignOptError::Evaluation(
                    "objective must be finite or an explicitly accepted positive-infinite merit"
                        .into(),
                ));
            }
            self.invalid += 1;
            return Ok((value == f64::INFINITY
                && self.options.invalid_objective == InvalidObjectivePolicy::PositiveInfinity)
                .then_some(value));
        }
        if self.best.as_ref().is_none_or(|(_, old)| value < *old) {
            self.best = Some((point.to_owned(), value));
        }
        Ok(Some(value))
    }

    /// Return whether the best finite objective of the run reached `objective_threshold`.
    ///
    /// The plain routes have no constraints, so the best finite objective decides. `None` and
    /// `Some(-inf)` never stop the run; `Some(+inf)` stops at the first finite objective.
    fn threshold_reached(&self) -> bool {
        self.options.objective_threshold.is_some_and(|target| {
            self.best
                .as_ref()
                .is_some_and(|(_, value)| *value <= target)
        })
    }

    /// Notify the callback, optionally retain a record, and return its requested stop decision.
    fn record(
        &mut self,
        iteration: usize,
        state: &ScalarPopulation,
        details: Option<PopulationDetails>,
        progress: &mut Option<&mut PopulationProgressCallback<'_>>,
    ) -> bool {
        self.record_with(iteration, || state.clone(), details, progress)
    }

    /// Record a completed iteration as `record` does, with a population snapshot built on demand.
    /// `population` runs only when a record exists and `history.populations` is true, and the
    /// record keeps the snapshot that it returns. Return the requested stop decision.
    fn record_with(
        &mut self,
        iteration: usize,
        population: impl FnOnce() -> ScalarPopulation,
        details: Option<PopulationDetails>,
        progress: &mut Option<&mut PopulationProgressCallback<'_>>,
    ) -> bool {
        self.completed = iteration;
        if !self.options.history.retain && progress.is_none() {
            return false;
        }
        let record = PopulationIteration {
            iteration,
            point: self.best.as_ref().map(|(x, _)| x.clone()),
            objective_value: self.best.as_ref().map(|(_, y)| *y),
            evaluations: self.ledger.counts().objective,
            invalid_evaluations: self.invalid,
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
            population: self.options.history.populations.then(population),
            details,
        };
        let stop = progress.as_mut().is_some_and(|callback| callback(&record));
        if self.options.history.retain {
            retain_record(&mut self.history, record, &self.options.history, |x| {
                x.iteration
            });
        }
        stop
    }

    /// Build a result using only evaluated rows and the best finite observation seen so far.
    fn finish(
        self,
        initial: ScalarPopulation,
        final_state: ScalarPopulation,
        status: PopulationStop,
        bounds: &DesignBox,
    ) -> PopulationResult {
        let mut feasible = self.best.as_ref().is_some_and(|(point, _)| {
            point
                .iter()
                .enumerate()
                .all(|(i, x)| x.is_finite() && *x >= bounds.lower()[i] && *x <= bounds.upper()[i])
        });
        let fallback = initial
            .objectives
            .iter()
            .position(|value| *value == Some(f64::INFINITY));
        feasible |= fallback.is_some();
        let planned_point = self
            .initial_plan
            .as_ref()
            .filter(|_| final_state.points.nrows() == 0)
            .and_then(|rows| (rows.nrows() > 0).then(|| rows.row(0).to_owned()));
        let solver_status = status;
        let status = if self.ledger.exhausted() {
            PopulationStop::MaxEvaluations
        } else {
            status
        };
        PopulationResult {
            solver_status,
            counts: self.ledger.counts(),
            qualification_available: final_state.points.nrows() > 0,
            planned_initial_population: self
                .options
                .retain_populations
                .then_some(self.initial_plan)
                .flatten(),
            point: self
                .best
                .as_ref()
                .map(|(x, _)| x.clone())
                .or_else(|| fallback.map(|row| initial.points.row(row).to_owned()))
                .or(planned_point),
            objective_value: self
                .best
                .as_ref()
                .map(|(_, y)| *y)
                .or_else(|| fallback.map(|_| f64::INFINITY)),
            status,
            success: status.is_convergence() && self.best.is_some() && feasible,
            feasible,
            n_iterations: self.completed,
            evaluations: self.ledger.counts().objective,
            invalid_evaluations: self.invalid,
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
            initial_population: self.options.retain_populations.then_some(initial),
            final_population: self.options.retain_populations.then_some(final_state),
            history: self.history.into(),
            initial_rng_state: self.initial_rng_state,
        }
    }
}

/// Copy the caller's generator before the first draw of a run, when it is a `ChaCha8Rng`.
///
/// Input: the caller-owned generator, after input validation and before any draw.
/// Output: a clone of its current state, or None for another generator type, whose state the
/// generic `Rng` interface cannot copy. The check is a downcast through `std::any::Any`, so the
/// generator type must be `'static`. Every draw of a run comes from this one generator, so a
/// clone of the copy, passed with the same inputs, options, and deterministic callbacks, repeats
/// the run.
fn copy_rng_state<R: Rng + 'static>(rng: &R) -> Option<ChaCha8Rng> {
    (rng as &dyn std::any::Any)
        .downcast_ref::<ChaCha8Rng>()
        .cloned()
}

/// Return how many more callback rows fit under an optional total limit. `None` is unlimited.
fn rows_left(limit: Option<usize>, used: usize) -> usize {
    limit.map_or(usize::MAX, |limit| limit.saturating_sub(used))
}

/// Fill missing initial rows and admit the complete initialization before any objective callback.
fn initialize(
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut impl Rng,
    run: &mut ScalarRun<'_>,
) -> Result<ScalarPopulation> {
    let points = initial_designs(
        bounds,
        initial,
        run.options.population_size,
        run.options.sampling,
        rng,
    )?;
    run.initial_plan = Some(points.clone());
    if !run.fits(points.nrows()) {
        return Ok(ScalarPopulation {
            points: Array2::zeros((0, bounds.dimension())),
            objectives: Vec::new(),
        });
    }
    // The initial rows are independent, so they form one objective batch.
    let objectives = run.evaluate_rows(points.view())?;
    Ok(ScalarPopulation { points, objectives })
}

/// Build finite feasible population rows after public-boundary validation.
fn initial_designs(
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    count: usize,
    sampling: PopulationSampling,
    rng: &mut impl Rng,
) -> Result<Array2<f64>> {
    validate_matrix_size(count, bounds.dimension())?;
    let supplied = initial.map_or(0, |x| x.nrows());
    let missing = count - supplied;
    let sampled = match sampling {
        PopulationSampling::Uniform => sample_box(bounds, missing, rng)?,
        PopulationSampling::LatinHypercube => sample_latin_hypercube(bounds, missing, rng)?,
    };
    let mut points = Array2::zeros((count, bounds.dimension()));
    if let Some(initial) = initial {
        points
            .slice_axis_mut(Axis(0), Slice::from(..supplied))
            .assign(&initial);
    }
    points
        .slice_axis_mut(Axis(0), Slice::from(supplied..))
        .assign(&sampled);
    Ok(points)
}

/// Return an initialization stop: incomplete initialization, an evaluated singleton box, or a
/// best initial objective at or below `PopulationOptions::objective_threshold`.
///
/// The threshold test runs only when the box is not fixed, so a fixed box reports `FixedBounds`.
fn initial_stop(
    bounds: &DesignBox,
    state: &ScalarPopulation,
    run: &ScalarRun<'_>,
    expected: usize,
) -> Option<PopulationStop> {
    if state.points.nrows() < expected {
        return Some(PopulationStop::MaxEvaluations);
    }
    if bounds.lower() == bounds.upper() && run.best.is_some() {
        return Some(PopulationStop::FixedBounds);
    }
    if run.threshold_reached() {
        return Some(PopulationStop::ObjectiveThreshold);
    }
    None
}

/// Validate box widths, population size, initial rows, tolerances, the objective threshold, and
/// retention before model work.
fn validate_population(
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    options: &PopulationOptions,
    minimum: usize,
) -> Result<()> {
    if options.population_size < minimum {
        return input_error(&format!("population_size must be at least {minimum}"));
    }
    validate_widths(bounds)?;
    validate_history(&options.history)?;
    if let Some(tolerance) = options.population_tolerance {
        nonnegative(tolerance, "population_tolerance")?;
    }
    if let Some(tolerance) = options.convergence_tolerance {
        nonnegative(tolerance, "convergence tolerance")?;
    }
    validate_objective_threshold(options)?;
    validate_initial(bounds, initial, options.population_size)?;
    validate_matrix_size(options.population_size, bounds.dimension())
}

/// Validate the population controls that need no box: the size, the history, the tolerances,
/// and the objective threshold.
///
/// The checks and messages are those of `validate_population`, which also checks the box and
/// the initial rows. The `validate` methods of the option records call this function.
fn validate_population_controls(options: &PopulationOptions, minimum: usize) -> Result<()> {
    if options.population_size < minimum {
        return input_error(&format!("population_size must be at least {minimum}"));
    }
    validate_history(&options.history)?;
    if let Some(tolerance) = options.population_tolerance {
        nonnegative(tolerance, "population_tolerance")?;
    }
    if let Some(tolerance) = options.convergence_tolerance {
        nonnegative(tolerance, "convergence tolerance")?;
    }
    validate_objective_threshold(options)
}

/// Reject a NaN `objective_threshold`; `None` and every other value are valid.
fn validate_objective_threshold(options: &PopulationOptions) -> Result<()> {
    if options.objective_threshold.is_some_and(f64::is_nan) {
        return input_error("objective_threshold must not be NaN");
    }
    Ok(())
}

/// Reject box-width overflow because displacement algorithms require finite physical differences.
fn validate_widths(bounds: &DesignBox) -> Result<()> {
    if bounds.lengths().iter().any(|x| !x.is_finite()) {
        return input_error(
            "population methods require finite box widths; rescale the design coordinates",
        );
    }
    Ok(())
}

/// Validate optional initial design rows without clipping or silently discarding supplied rows.
fn validate_initial(
    bounds: &DesignBox,
    initial: Option<ArrayView2<'_, f64>>,
    limit: usize,
) -> Result<()> {
    if let Some(points) = initial {
        if points.nrows() > limit || points.ncols() != bounds.dimension() {
            return input_error("initial rows must fit the population and match the box dimension");
        }
        if bounds.contains(points)?.iter().any(|x| !x) {
            return input_error("initial points must be finite and inside the inclusive box");
        }
    }
    Ok(())
}

/// Reject zero history strides and zero record caps before the solver starts.
fn validate_history(options: &PopulationHistoryOptions) -> Result<()> {
    if options.stride == 0 || options.limit == Some(0) {
        return input_error("history stride and any history limit must be positive");
    }
    Ok(())
}

/// Retain the first, stride-aligned, and latest records, subject to the optional newest-record cap.
fn retain_record<T>(
    history: &mut VecDeque<T>,
    record: T,
    options: &PopulationHistoryOptions,
    index: impl Fn(&T) -> usize,
) {
    if history
        .back()
        .is_some_and(|x| index(x) != 1 && !index(x).is_multiple_of(options.stride))
    {
        history.pop_back();
    }
    history.push_back(record);
    // Each call adds one record after an optional removal, so at most one record exceeds the
    // limit. A deque drops it in constant time, without moving the kept records.
    if options.limit.is_some_and(|limit| history.len() > limit) {
        history.pop_front();
    }
}

/// Test absolute population range only when all observations are finite and tolerance is enabled.
fn scalar_spread(values: &[Option<f64>], tolerance: Option<f64>) -> bool {
    let Some(tolerance) = tolerance else {
        return false;
    };
    if values.is_empty()
        || values
            .iter()
            .any(|value| !value.is_some_and(f64::is_finite))
    {
        return false;
    }
    let low = values
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let high = values
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    // An overflowing finite range cannot pass a finite absolute tolerance.
    high - low <= tolerance
}

/// Find the first equal source row for each changed proposal after domain projection.
/// Inputs contain finite aligned rows and one changed flag per proposal. New siblings are not cached.
/// Output: for each proposal, the first index of an equal source row, or None.
///
/// A map from each source row to its first index replaces a scan of all source rows for each
/// proposal, so the search costs O(n d) expected work instead of O(n^2 d). See `DesignKey` for
/// why the map finds the same rows as the scan.
fn matching_population_rows(
    candidates: &Array2<f64>,
    starting: &Array2<f64>,
    changed: &[bool],
) -> Vec<Option<usize>> {
    let mut first_rows: HashMap<DesignKey<'_>, usize> = HashMap::with_capacity(starting.nrows());
    for (index, row) in starting.rows().into_iter().enumerate() {
        first_rows.entry(DesignKey(row)).or_insert(index);
    }
    candidates
        .rows()
        .into_iter()
        .enumerate()
        .map(|(row, point)| {
            if changed[row] {
                first_rows.get(&DesignKey(point)).copied()
            } else {
                None
            }
        })
        .collect()
}

/// Borrow a finite design row as an exact map key.
///
/// Two keys are equal when the rows are numerically equal (`==`). The hash reads the bit pattern
/// of each coordinate, with `-0.0` hashed as `0.0`, so equal finite rows have equal hashes.
/// Use it only for finite rows: NaN is not equal to itself, which a map key requires.
struct DesignKey<'a>(ArrayView1<'a, f64>);

impl std::hash::Hash for DesignKey<'_> {
    /// Hash the coordinate bit patterns, with negative zero as positive zero.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for &value in self.0 {
            if value == 0.0 { 0.0_f64 } else { value }
                .to_bits()
                .hash(state);
        }
    }
}

impl PartialEq for DesignKey<'_> {
    /// Compare the rows numerically, coordinate by coordinate.
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for DesignKey<'_> {}

/// Return an owned exact key of a finite design, with the equality of `DesignKey`: one bit
/// pattern per coordinate, with `-0.0` as `0.0`. Equal keys mean numerically equal designs.
fn owned_design_key(point: ArrayView1<'_, f64>) -> Vec<u64> {
    point
        .iter()
        .map(|&value| if value == 0.0 { 0.0_f64 } else { value }.to_bits())
        .collect()
}

/// Return the absolute range tolerance of the default spread test: `convergence_tolerance` when
/// it is set, else `population_tolerance`; `None` disables the test.
///
/// The stop test and the spread qualification of records and results read this one tolerance,
/// so a spread stop qualifies with the tolerance of the test that stopped the run, as in
/// DesignOptPy, where `convergence_options` replaces `population_tolerance`.
fn spread_tolerance(options: &PopulationOptions) -> Option<f64> {
    options
        .convergence_tolerance
        .or(options.population_tolerance)
}

/// Apply the default finite range criterion or successive-best change for a singleton.
/// None disables default convergence unless an explicit convergence tolerance overrides it.
///
/// A larger population tests the range of `values` against `spread_tolerance(options)`. One
/// member tests the change of the best value against `convergence_tolerance`, or `1e-6` when only
/// `population_tolerance` is set.
fn default_population_converged(
    values: &[Option<f64>],
    previous_best: Option<f64>,
    current_best: Option<f64>,
    options: &PopulationOptions,
) -> bool {
    if values.len() == 1 {
        let tolerance = options
            .convergence_tolerance
            .or_else(|| options.population_tolerance.map(|_| 1e-6));
        tolerance
            .zip(previous_best.zip(current_best))
            .is_some_and(|(tolerance, (old, next))| {
                old.is_finite() && next.is_finite() && (next - old).abs() <= tolerance
            })
    } else {
        scalar_spread(values, spread_tolerance(options))
    }
}

/// Compare finite objectives while ranking invalid observations after every finite observation.
fn better(candidate: Option<f64>, previous: Option<f64>) -> bool {
    candidate.is_some_and(|candidate| previous.is_none_or(|old| candidate < old))
}

/// Return the differential base vectors `x_r1` and the unscaled difference vectors `x_r2 - x_r3`.
///
/// Inputs: the population at generation start, one design per row, and the three source indices
/// of each target. Output: two matrices with one row per target. Each entry repeats the float
/// operation of the mutation step, so a record built afterwards equals the generation values.
fn mutation_vectors(starting: &Array2<f64>, sources: &[[usize; 3]]) -> (Array2<f64>, Array2<f64>) {
    let shape = (sources.len(), starting.ncols());
    let base = Array2::from_shape_fn(shape, |(row, column)| starting[(sources[row][0], column)]);
    let difference = Array2::from_shape_fn(shape, |(row, column)| {
        starting[(sources[row][1], column)] - starting[(sources[row][2], column)]
    });
    (base, difference)
}

/// Draw three distinct source indices while excluding a target in a population of at least four rows.
fn distinct_three_excluding(count: usize, excluded: usize, rng: &mut impl Rng) -> [usize; 3] {
    let [a, b, c] = distinct_three(count - 1, rng);
    [a, b, c].map(|index| index + usize::from(index >= excluded))
}

/// Draw three distinct indices from a population of at least three members.
fn distinct_three(count: usize, rng: &mut impl Rng) -> [usize; 3] {
    let a = rng.random_range(0..count);
    let mut b = rng.random_range(0..count - 1);
    if b >= a {
        b += 1;
    }
    let mut c = rng.random_range(0..count - 2);
    for excluded in [a.min(b), a.max(b)] {
        if c >= excluded {
            c += 1;
        }
    }
    [a, b, c]
}

/// Validate a proposed dense matrix's byte count before allocation.
fn validate_matrix_size(rows: usize, columns: usize) -> Result<()> {
    if rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return input_error("population matrix exceeds addressable memory");
    }
    Ok(())
}

/// Validate a finite probability input in the closed unit interval.
fn probability(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return input_error(&format!("{name} must be finite and in [0, 1]"));
    }
    Ok(())
}

/// Validate one finite nonnegative numerical option.
fn nonnegative(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return input_error(&format!("{name} must be finite and nonnegative"));
    }
    Ok(())
}

/// Validate one finite strictly positive numerical option.
fn positive(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return input_error(&format!("{name} must be finite and positive"));
    }
    Ok(())
}

/// Return a typed public-configuration error with the supplied explanatory message.
fn input_error<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}
