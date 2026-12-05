//! Product-family design (PFD) study of five quadrotor products with solution spaces.
//!
//! The study designs a family of five quadrotor products in these steps:
//! 1. Seeds. The stored start of each product is checked and, when it fails, repaired into a
//!    qualified seed (`uav_seed_search`). A seed is a valid design inside the bounds.
//! 2. Solution spaces. Stochastic solution space optimization (SSO) grows a box solution space and
//!    a component solution space around each seed.
//! 3. Product-family design. For each catalogue component, the search finds the feasible
//!    assignments inside the box spaces and inside the component spaces. It then minimizes the
//!    cost of each assignment.
//! 4. Solution-compensation spaces (optional, off by default). A-space regions of the shared
//!    components are grown, in which a propeller (B-space) search evaluates each sample; then the
//!    propeller regions are grown with the shared family fixed (`compensation_study`).
//! 5. Commonality heuristic. A clique cover estimates the smallest number of designs of each component.
//! 6. Metaheuristic. A genetic algorithm (GA) repeats the family search of each component.
//! 7. Independent designs. Pattern search minimizes the cost of each product alone, from several
//!    valid starts, as the cost reference of the family.
//!
//! The cost summary then compares the cheapest family of each search with the independent designs.
//! A preview (`UavStudyOptions::run_optimization` false) evaluates the stored start of each product
//! with the model (`preview_stored_designs`) and runs none of the steps.
//!
//! Terms. A design is good when it meets all performance requirements of its product. It is
//! physically feasible when each component lies inside its catalogue hull. A valid design is good
//! and physically feasible. A commonality pattern lists the products that share one component
//! design. An assignment gives each product a group label; equal labels share one design.
//! A product needs four motors and four propellers, so these components have four times the
//! product demand. The cost of one component design with demand `n` and unit cost `c(x)` is
//! `n*c(x)*n^e`. Each distinct design adds the complexity cost. Sharing raises the demand of a
//! design and lowers its unit cost when the exponent `e` is negative (economies of scale).
//!
//! Solvers. Each assignment cost search runs constrained pattern search first. Then sequential
//! quadratic programming (SQP) refines the pattern-search design on a tightened problem: each
//! region score and hull deficit moves inward by the back-off `d`, and each bound moves inward by
//! `d` times its width. A refined design that meets the tightened problem with the SQP tolerance
//! `d/10` meets the original problem with a margin. The cost search returns the cheapest design
//! that passed the exact check, of all designs that both phases evaluated. The family search
//! then checks that design and the assignment start again, and it keeps the cheaper one.
//!
//! Limits. Every search is local and bounded. Exhausted allowances and finite samples prove no
//! global optimum and no infeasibility. The solution spaces come from finite samples, so a design
//! inside a space can still fail a requirement; step 7 checks every start exactly.
//! Step 4 evaluates each A-space sample with a bounded propeller search, so it costs far more than
//! step 2, and a rejected A-space sample can be a search miss.
//!
//! Random streams and threads. Each product of step 2 and each GA run of step 6 draws from its own
//! ChaCha8 stream of the study seed (`product_stream`, `metaheuristic_stream`). Steps 3 to 5 and
//! the seed and A-space searches of step 4 share the study stream (`study_stream`). Independent
//! streams make the units independent, so `UavStudyOptions::workers` can run the products of
//! steps 2 and 7 and the GA runs of step 6 on several threads with the same results as one thread.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

use crate::applications::{
    CatalogueHull, CatalogueTolerance, FleetConfig, QuadrotorCatalogues, QuadrotorComponent,
    QuadrotorConfig, QuadrotorModel, QuadrotorOptions, battery_cost, esc_cost, frame_cost,
    motor_cost, propeller_cost, quadrotor_uav_model,
};
use designopt_core::parallel::{WorkerCount, item_stream};
use designopt_core::{
    DesignBox, DesignEvaluation, DesignEvaluator, DesignOptError, DistanceMetric, Result,
    sample_latin_hypercube,
};
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintResiduals, ConstraintTolerances, DEFAULT_CONSTRAINT_TOLERANCE,
    NonlinearConstraints, SqpHessian, SqpOptions, sequential_quadratic_programming_with_callbacks,
};
use designopt_point::line_search::{BacktrackingOptions, backtracking_search};
use designopt_point::{
    ConstrainedPatternSearchOptions, ConstrainedPatternSearchResult, LineSearchResult, Objective,
    PatternSearchOptions, PointBounds, pattern_search_with_constraints,
};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, ConvexHullRegion, CornerRemovalRegion, PlanarRegion,
    PlanarRegionOptions, Region, RegionResult, ShapeDefinition,
};
use designopt_sso::components::{
    ComponentIterationRecord, ComponentLayout, ComponentOptimizationResult, ComponentSsoCallbacks,
    ComponentSsoOptions, initialize_component_regions_with_factories,
    optimize_components_with_callbacks,
};
use designopt_sso::evaluation::{
    CompensationDistancePolicy, CompensationEvaluator, CompensationOptions, CompensationSpace,
    SequentialCompensationOptimizer,
};
use designopt_sso::family::{
    AssignmentGeneticOptions, AssignmentOrder, AssignmentScheme, CliqueSelectionMethod,
    CommonDesignExecution, CommonDesignOptions, CommonalityValidationResult,
    ContinuousOptimizerOutput, ContinuousOptimizerRequest, ContinuousSearchMethod,
    ContinuousSearchOptions, FamilyAssignmentSearch, FamilyContinuousOptimizer, FamilyExecution,
    FamilyGeometry, FamilyOptimizationOptions, FamilyOptimizationResult, FamilyTrial,
    GroupingExecution, GroupingOptions, GroupingResult, LinearInequalities,
    PreparedFamilyAssignment, SearchOutcome, clique_compatible_groups,
    optimize_product_family_runs, optimize_product_family_with_execution,
    restricted_assignment_schemes, validate_component_commonality, vectors_for_assignment_scheme,
};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, OptimizationPhase,
    TrimmingPasses, optimize_box_with,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::progress_blocks::{ProgressEvent, for_each_with_progress, map_with_progress};
use crate::uav_figures::UavFigureOptions;
use crate::uav_seed_search::{
    SeedRepairOptions, UavProblem, UavSeedEvaluator, UavSeedSearchOptions, UavSeedSearchResult,
    UavSeedStarts, UavStartSampler, uav_seed_search, uav_variant_evaluator,
};

/// Stream number of the study stream of steps 3 to 5. Step 2 uses the numbers below it.
const STUDY_STREAM: u64 = 1 << 32;
/// Stream number of the first GA run of step 6. The study stream uses the number below this block.
const METAHEURISTIC_STREAMS: u64 = 2 << 32;
/// Largest number of GA runs per component of step 6: the run number fills the low 32 bits of a stream number.
const METAHEURISTIC_RUN_LIMIT: u64 = 1 << 32;

/// Return the random stream of one product of step 2: stream number `product` of `random_seed`.
///
/// ChaCha8 generators with one seed and different stream numbers give unrelated sequences.
/// The stream numbers of the study never repeat: products use `0..2^32`, the study stream uses
/// `2^32`, and the GA runs use `2^33` and up.
pub fn product_stream(random_seed: u64, product: usize) -> ChaCha8Rng {
    item_stream(random_seed, product as u64)
}

/// Return the study stream of steps 3 to 5 and of the seed and A-space searches of step 4:
/// stream number `2^32`.
pub fn study_stream(random_seed: u64) -> ChaCha8Rng {
    item_stream(random_seed, STUDY_STREAM)
}

/// Return the random stream of one GA run of step 6: stream number `2^33 + component * 2^32 + run`.
///
/// `component` is the zero-based position of the component (`QuadrotorComponent::output_column`) and
/// `run` the zero-based run of that component, below `2^32`. The component fills the high bits and the
/// run the low 32 bits, so the stream of a run does not depend on the number of runs per component:
/// run 1 of the motor is the same with 2 and with 5 runs. Distinct pairs give distinct stream numbers.
pub fn metaheuristic_stream(random_seed: u64, component: usize, run: usize) -> ChaCha8Rng {
    item_stream(
        random_seed,
        METAHEURISTIC_STREAMS + ((component as u64) << 32) + run as u64,
    )
}

/// Settings of the product-family study. `Default` gives the full study.
///
/// A smaller budget runs faster but can give smaller regions, fewer shared designs, and other
/// costs. `fast_first_run` states such a budget for a first look.
#[derive(Debug, Clone)]
pub struct UavStudyOptions {
    /// Seed of the private ChaCha8 random streams. Default 4.
    /// Each product of step 2 and each GA run of step 6 draws from its own stream of this seed, and
    /// steps 3 to 5 share one more stream (see `product_stream`, `metaheuristic_stream`, `study_stream`).
    pub random_seed: u64,
    /// Threads of the parallel steps: the products of steps 2 and 7 and the GA runs of step 6.
    /// Default one worker: the serial loop on the calling thread, which prints each progress line as it occurs.
    /// Results do not depend on the worker count, because each unit uses only its own inputs and
    /// random stream. With more workers, the progress block of a unit prints when that unit and every
    /// earlier unit have ended, and a measured time includes the wait for a processor.
    pub workers: WorkerCount,
    /// Run steps 1 to 7. Default true. False evaluates the stored designs only
    /// ([`preview_stored_designs`]), runs no search, and draws no figure.
    pub run_optimization: bool,
    /// Run the solution-compensation study of step 4. Default false.
    pub use_compensation: bool,
    /// Run the commonality heuristic of step 5. Default true.
    pub run_commonality_heuristic: bool,
    /// Run the metaheuristic study of step 6. Default true.
    pub run_metaheuristic: bool,
    /// Iterations of each SSO phase, exploration and consolidation. Positive. Default 300.
    pub maximum_iterations: usize,
    /// Designs sampled in each SSO iteration. Positive. Default 300.
    pub number_samples: usize,
    /// Initial growth rate of every SSO search, as a fraction of each domain width. Default 0.01.
    /// Adaptive growth then changes the rate from the accepted fraction of each batch. A larger
    /// start rate, such as the generic box default 0.1, makes the first racer boxes almost empty:
    /// the rate collapses and the search ends with `NoValidSample` ([`Self::box_sso_options`]).
    pub growth_rate: f64,
    /// Accepted fraction that adaptive growth aims at, in `(0,1]`. Default 0.8.
    pub target_accepted_fraction: f64,
    /// Fewest padding rows of each component iteration. Default 1000.
    pub minimum_padding: usize,
    /// Most padding rows of each component iteration. Default 10000.
    pub maximum_padding: usize,
    /// Cut-adding updates between redundancy proofs of each planar region. Positive. Default 5.
    /// A smaller value checks more often and costs more. A larger value keeps redundant cuts longer.
    pub check_redundancy_cadence: usize,
    /// Rows of each planar region that trimming keeps as shape rows. Default
    /// [`ShapeDefinition::None`], which keeps no shape rows.
    pub shape_definition: ShapeDefinition,
    /// Controls of the phase I seed repairs of steps 1 and 4. Default: 60 SQP iterations and exact
    /// reuse of repeated designs (`reuse_repeated_designs`), because the quadrotor model is deterministic.
    pub seed_repair: SeedRepairOptions,
    /// Allowance of each assignment cost search of steps 3 and 6, in evaluated designs.
    /// None leaves the solver iteration limits as the only bound. Default None.
    /// The commonality checks of step 6 use the same allowance.
    pub family_maximum_evaluations: Option<usize>,
    /// Allowance of each commonality check of steps 3 and 5, in evaluated designs. Positive. Default 3000.
    pub commonality_maximum_evaluations: usize,
    /// Allowance of the independent-design search from each start (step 7), in objective and
    /// constraint callback rows. None leaves the iteration limit as the only bound. Default 100000.
    pub individual_maximum_evaluations: Option<usize>,
    /// Constraint tolerance of the cost searches, the step 6 commonality checks, and step 7.
    /// Zero accepts only designs whose every constraint value is nonpositive. Default 0.
    pub constraint_tolerance: f64,
    /// Inward back-off `d` of the SQP refinement of the component cost searches. Nonnegative. Default 1e-4.
    /// The box cost searches refine without back-off.
    pub constraint_backoff: f64,
    /// Sampled starts of each seed search of step 4. None uses ten per searched coordinate:
    /// 130 for the full-design seeds and 30 for the propeller seeds of each product. Default None.
    pub compensation_seed_maximum_attempts: Option<usize>,
    /// Allowance of each B-space (propeller) search of step 4, in objective and constraint callback rows of the
    /// native SQP, including numerical derivative probes (`ConstrainedOptions::max_evaluations`). Positive. Default 3000.
    /// An exhausted allowance stops that search, so a rejected A-space sample can be a search miss.
    pub compensation_maximum_evaluations: usize,
    /// Allowance of each full-design recovery of step 4, in callback rows. Positive. Default 1000.
    pub recovery_maximum_evaluations: usize,
    /// Independent GA runs per component in step 6. Positive and at most `2^32`. Default 5.
    /// Run `r` of a component uses the same stream for every run count (`metaheuristic_stream`).
    pub number_metaheuristic_runs: usize,
    /// Assignments in each GA generation. Positive. Default 5.
    pub metaheuristic_population_size: usize,
    /// Largest number of GA generations. Default 20.
    pub metaheuristic_generations: usize,
    /// Share the solved assignments of the GA runs of one component in step 6. Default false.
    ///
    /// With sharing, the runs of one component run in order in one library call
    /// (`optimize_product_family_runs`), and a later run reuses each assignment that an earlier run
    /// solved instead of solving it again. The quadrotor cost and constraints are deterministic, and the
    /// cost search draws no random numbers (`AssignmentCostSearch` declares
    /// `FamilyContinuousOptimizer::is_repeatable`, which the library call requires), so the GA decisions,
    /// the best designs, and the costs stay the same. Tradeoff: the later runs do less work and end
    /// sooner, so the run times of step 6 do not describe independent runs. Keep this off to report
    /// the run-time distribution of independent runs. Sharing needs the runs in order, so it
    /// requires one worker.
    pub share_metaheuristic_assignments: bool,
    /// Keep the iteration records of every SSO search and the candidates of every GA run. Default true.
    /// The work counts stay available when false. The exhaustive family searches always keep their candidates.
    pub retain_history: bool,
    /// Draw the figures of the run. Default true. False draws no figure, also with a run folder.
    /// With a run folder, the binary `application_uav_product_family` still rebuilds every region
    /// once for the figure data of `Results.json`, so the saved run can be drawn later
    /// (`--redraw`). The saved run then holds its console record, the checkpoints, and
    /// `Results.json`. `case_figures` applies only when this setting is true.
    pub create_figures: bool,
    /// With a run folder, also draw the case figures: one figure per assignment of each family
    /// search that had a cost search, the convergence figures of every SSO search, and with step 4
    /// the B-space work counts of each product. Default true. They number in the hundreds and are
    /// only saved. Without a run folder, no figure is drawn. False saves only the summary figures.
    pub case_figures: bool,
    /// Display settings of the figures: the base size and the median, runtime, and cost-title
    /// toggles. Default [`UavFigureOptions::default`], every element at the default sizes.
    pub figures: UavFigureOptions,
}

impl Default for UavStudyOptions {
    /// Return the full study (every step except the optional step 4): 300 exploration and 300
    /// consolidation iterations with 300 samples, growth rate 0.01, target 0.8, padding 1000 to
    /// 10000, cadence 5, no shape rows, seed repairs that reuse repeated designs, family searches
    /// without an allowance, 3000 evaluations per commonality check, 100000 rows per independent
    /// search, tolerance 0, back-off 1e-4, and five GA runs of 5 assignments and 20 generations, all
    /// on one worker, with the summary and case figures at the default sizes.
    fn default() -> Self {
        Self {
            random_seed: 4,
            workers: WorkerCount::ONE,
            run_optimization: true,
            use_compensation: false,
            run_commonality_heuristic: true,
            run_metaheuristic: true,
            maximum_iterations: 300,
            number_samples: 300,
            growth_rate: 0.01,
            target_accepted_fraction: 0.8,
            minimum_padding: 1000,
            maximum_padding: 10_000,
            check_redundancy_cadence: 5,
            shape_definition: ShapeDefinition::None,
            seed_repair: SeedRepairOptions {
                reuse_repeated_designs: true,
                ..Default::default()
            },
            family_maximum_evaluations: None,
            commonality_maximum_evaluations: 3000,
            individual_maximum_evaluations: Some(100_000),
            constraint_tolerance: 0.0,
            constraint_backoff: 1e-4,
            compensation_seed_maximum_attempts: None,
            compensation_maximum_evaluations: 3000,
            recovery_maximum_evaluations: 1000,
            number_metaheuristic_runs: 5,
            metaheuristic_population_size: 5,
            metaheuristic_generations: 20,
            share_metaheuristic_assignments: false,
            retain_history: true,
            create_figures: true,
            case_figures: true,
            figures: UavFigureOptions::default(),
        }
    }
}

impl UavStudyOptions {
    /// Return small budgets for a first run of every step.
    ///
    /// The budgets are 15 iterations of each SSO phase with 100 samples, padding 100 to 1000,
    /// 2000 evaluations per cost search, 300 per commonality check, 4000 rows per independent
    /// search, and two GA runs. The other settings stay at the full study values.
    /// Tradeoff: the regions are much smaller, so fewer products can share a design, and the
    /// costs differ from the full study.
    pub fn fast_first_run() -> Self {
        Self {
            maximum_iterations: 15,
            number_samples: 100,
            minimum_padding: 100,
            maximum_padding: 1000,
            family_maximum_evaluations: Some(2000),
            commonality_maximum_evaluations: 300,
            individual_maximum_evaluations: Some(4000),
            number_metaheuristic_runs: 2,
            ..Self::default()
        }
    }

    /// Return the box SSO settings of step 2.
    ///
    /// Both phases run a fixed number of iterations with adaptive growth. The Omega2 requirement
    /// space accepts good designs and counts physically feasible designs as useful. Leanness
    /// after every trimming removes regions without useful evaluated support. Trimming runs one
    /// pass for each score order (ascending, then descending).
    ///
    /// The small initial growth rate matters. From a seed box of zero volume, a large first
    /// growth step samples a box in which almost no design is valid. Each such batch rolls back
    /// and cuts the rate by the smallest growth factor. The rate then collapses, the trimmed box
    /// keeps a small valid fraction, and a consolidation batch without a valid design ends the
    /// search with `NoValidSample`.
    pub fn box_sso_options(&self) -> BoxSsoOptions {
        let mut options = BoxSsoOptions {
            number_samples: self.number_samples,
            maximum_exploration_iterations: Some(self.maximum_iterations),
            maximum_consolidation_iterations: Some(self.maximum_iterations),
            growth_rate: self.growth_rate,
            target_accepted_fraction: self.target_accepted_fraction,
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            retain_history: self.retain_history,
            ..Default::default()
        };
        options.trimming.passes = TrimmingPasses::Single;
        options
    }

    /// Return the component SSO settings of step 2.
    ///
    /// They add to the box settings: padding rows from the combined proposal box enter trimming
    /// as acceptable rows that are not useful, shape rows never count as useful, and consolidation
    /// does not reuse the rows of earlier iterations.
    pub fn component_sso_options(&self) -> ComponentSsoOptions {
        let mut options = ComponentSsoOptions {
            number_samples: self.number_samples,
            maximum_exploration_iterations: Some(self.maximum_iterations),
            maximum_consolidation_iterations: Some(self.maximum_iterations),
            growth_rate: self.growth_rate,
            target_accepted_fraction: self.target_accepted_fraction,
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            use_padding: true,
            minimum_padding: self.minimum_padding,
            maximum_padding: Some(self.maximum_padding),
            shape_samples_useful_exploration: false,
            shape_samples_useful_consolidation: false,
            reuse_previous_samples: false,
            retain_iterations: self.retain_history,
            ..Default::default()
        };
        options.trimming.passes = TrimmingPasses::Single;
        options
    }

    /// Return the planar region settings of the component searches: the selected redundancy
    /// cadence and shape definition, and the library defaults otherwise.
    pub fn planar_region_options(&self) -> PlanarRegionOptions {
        PlanarRegionOptions {
            check_redundancy_cadence: self.check_redundancy_cadence,
            shape_definition: self.shape_definition,
            ..Default::default()
        }
    }

    /// Reject settings that the study cannot use, before any model work.
    ///
    /// # Errors
    ///
    /// `InvalidInput` that names the failed rule: a zero budget, unordered padding, a tolerance
    /// that is not finite and nonnegative, a back-off outside `[0, 0.5)`, shared GA assignments with
    /// more than one worker, more than `2^32` GA runs, or invalid figure
    /// ([`UavFigureOptions::validate`]), SSO, or planar region settings.
    pub fn validate(&self) -> Result<()> {
        if self.maximum_iterations == 0
            || self.number_samples == 0
            || self.commonality_maximum_evaluations == 0
            || self.family_maximum_evaluations == Some(0)
            || self.individual_maximum_evaluations == Some(0)
            || self.compensation_seed_maximum_attempts == Some(0)
            || self.compensation_maximum_evaluations == 0
            || self.recovery_maximum_evaluations == 0
            || self.number_metaheuristic_runs == 0
            || self.metaheuristic_population_size == 0
            || self.minimum_padding > self.maximum_padding
            || !self.constraint_tolerance.is_finite()
            || self.constraint_tolerance < 0.0
            || !self.constraint_backoff.is_finite()
            || self.constraint_backoff < 0.0
            || self.constraint_backoff >= 0.5
        {
            return Err(DesignOptError::InvalidInput(
                "study budgets must be positive, padding ordered, the tolerance finite and nonnegative, and the back-off in [0, 0.5)".into(),
            ));
        }
        if self.share_metaheuristic_assignments && !self.workers.is_serial() {
            return Err(DesignOptError::InvalidInput(
                "sharing GA assignments runs the step 6 runs in order, so it needs one worker"
                    .into(),
            ));
        }
        if self.number_metaheuristic_runs as u64 > METAHEURISTIC_RUN_LIMIT {
            return Err(DesignOptError::InvalidInput(
                "number_metaheuristic_runs must be at most 2^32, so that every GA run has its own stream".into(),
            ));
        }
        self.figures.validate()?;
        self.box_sso_options().validate()?;
        self.component_sso_options().validate()?;
        self.planar_region_options()
            .validate()
            .map_err(|error| DesignOptError::InvalidInput(error.to_string()))
    }
}

/// The study settings that one unit of a parallel step reads (a product of steps 2 and 7, or a GA run
/// of step 6), copied from `UavStudyOptions` on the calling thread.
///
/// `UavStudyOptions` holds the seed-repair solver settings. Their type can hold a shared evaluation
/// ledger, so it cannot be shared between threads. The units need none of those settings, so they
/// read this copy. Each field has the meaning of its `UavStudyOptions` source.
#[derive(Debug, Clone)]
struct UnitSettings {
    random_seed: u64,
    box_sso: BoxSsoOptions,
    component_sso: ComponentSsoOptions,
    planar: PlanarRegionOptions,
    family_maximum_evaluations: Option<usize>,
    individual_maximum_evaluations: Option<usize>,
    constraint_tolerance: f64,
    constraint_backoff: f64,
    number_metaheuristic_runs: usize,
    metaheuristic_population_size: usize,
    metaheuristic_generations: usize,
    retain_history: bool,
}

impl UnitSettings {
    /// Copy the unit settings of `options`.
    fn new(options: &UavStudyOptions) -> Self {
        Self {
            random_seed: options.random_seed,
            box_sso: options.box_sso_options(),
            component_sso: options.component_sso_options(),
            planar: options.planar_region_options(),
            family_maximum_evaluations: options.family_maximum_evaluations,
            individual_maximum_evaluations: options.individual_maximum_evaluations,
            constraint_tolerance: options.constraint_tolerance,
            constraint_backoff: options.constraint_backoff,
            number_metaheuristic_runs: options.number_metaheuristic_runs,
            metaheuristic_population_size: options.metaheuristic_population_size,
            metaheuristic_generations: options.metaheuristic_generations,
            retain_history: options.retain_history,
        }
    }
}

/// Return the full-design columns of one component in component order.
pub fn component_columns(component: QuadrotorComponent) -> Vec<usize> {
    (component.first_column()..component.first_column() + component.dimension()).collect()
}

/// Return the component layout of the 13-variable quadrotor design.
pub fn quadrotor_layout() -> Result<ComponentLayout> {
    ComponentLayout::new(
        QuadrotorComponent::all()
            .iter()
            .map(|component| component_columns(*component))
            .collect(),
        13,
    )
}

/// Return the number of units of one component in one aircraft: four motors and four propellers,
/// and one frame, controller, and battery.
pub fn demand_scale(component: QuadrotorComponent) -> f64 {
    match component {
        QuadrotorComponent::Motor | QuadrotorComponent::Propeller => 4.0,
        _ => 1.0,
    }
}

/// Return the unit cost of one component design, in the source monetary units.
/// The design holds positive finite component coordinates in component order.
///
/// # Errors
///
/// `InvalidInput` for a wrong design length or a nonpositive or nonfinite coordinate, also one that the cost fit
/// does not read.
pub fn component_unit_cost(
    component: QuadrotorComponent,
    design: ArrayView1<'_, f64>,
) -> Result<f64> {
    if design.len() != component.dimension()
        || design
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(format!(
            "a {component:?} design needs {} positive finite coordinates",
            component.dimension()
        )));
    }
    let value = design.slice_axis(
        Axis(0),
        Slice::from(component.cost_column()..component.cost_column() + 1),
    );
    let cost = match component {
        QuadrotorComponent::Motor => motor_cost(value)?,
        QuadrotorComponent::Frame => frame_cost(value)?,
        QuadrotorComponent::Esc => esc_cost(value)?,
        QuadrotorComponent::Battery => battery_cost(value)?,
        QuadrotorComponent::Propeller => propeller_cost(value)?,
    };
    Ok(cost[0])
}

/// Return the production and complexity cost of one component assignment.
///
/// `packed` holds the design of each group, in canonical group order, `component.dimension()`
/// values per group. The cost is `sum over groups (n*c(x)*n^e) + complexity_cost*groups`. The
/// demand `n` of a group is the demand scale times the units of its products. A group without
/// demand adds only its complexity cost, because `0^e` is undefined for a negative `e`.
///
/// # Errors
///
/// `InvalidInput` when `packed` does not hold one component design per group or the assignment
/// does not hold one group label per product; the errors of the unit cost.
pub fn assignment_cost(
    problem: &UavProblem,
    component: QuadrotorComponent,
    packed: ArrayView1<'_, f64>,
    assignment: &AssignmentScheme,
) -> Result<f64> {
    let width = component.dimension();
    if packed.len() != width * assignment.number_of_groups()
        || assignment.groups().len() != problem.number_units.len()
    {
        return Err(DesignOptError::InvalidInput(
            "assignment design needs one component design per group and one group label per product".into(),
        ));
    }
    let mut cost = 0.0;
    for (group, members) in assignment.memberships().iter().enumerate() {
        let units: usize = members
            .iter()
            .map(|member| problem.number_units[*member])
            .sum();
        let demand = demand_scale(component) * units as f64;
        if demand > 0.0 {
            let block = packed.slice_axis(Axis(0), Slice::from(group * width..(group + 1) * width));
            cost += demand
                * component_unit_cost(component, block)?
                * demand.powf(problem.economies_of_scale_factor);
        }
    }
    Ok(cost + problem.complexity_cost * assignment.number_of_groups() as f64)
}

/// Return the signed hull deficit of one component design as a one-entry inequality.
/// A nonpositive value lies inside the catalogue hull, with the local roundoff allowance.
pub fn hull_deficit(hull: &CatalogueHull, design: ArrayView1<'_, f64>) -> Result<Vec<f64>> {
    Ok(hull
        .classify(design.insert_axis(Axis(0)), CatalogueTolerance::default())?
        .score
        .to_vec())
}

/// Return the catalogue hull facets as linear rows `A*x <= b` in the component coordinates.
///
/// A facet with point `p` and inward normal `n` gives the row `-n*x <= -n*p + m`. The outward
/// move `m = 1e-12*(|n|*(xmax + w) + |n|*|p|)` uses the largest coordinate magnitude `xmax` of
/// the component domain and the coordinate range `w` of the facet points.
///
/// The hull check accepts a design when `-n*(x-p)` is at most its local roundoff allowance. That
/// allowance and the rounding of the row are below about `1e-14*|n|*(xmax + |p| + w)`, so `m`
/// is more than 100 times larger. Every design that passes the hull check therefore meets the
/// rows. The rows are an outer description of the hull, so the emptiness certificate of the
/// linear-program commonality test stays valid. The hull check stays the check of every witness.
pub fn hull_rows(hull: &CatalogueHull, domain: &DesignBox) -> LinearInequalities {
    let normals = hull.inward_normals();
    let points = hull.facet_points();
    let magnitude = Array1::from_shape_fn(domain.dimension(), |column| {
        domain.lower()[column]
            .abs()
            .max(domain.upper()[column].abs())
    });
    let width = Array1::from_shape_fn(points.ncols(), |column| {
        let values = points.column(column);
        values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - values.iter().copied().fold(f64::INFINITY, f64::min)
    });
    let rhs = Array1::from_shape_fn(hull.facet_count(), |facet| {
        let normal = normals.row(facet);
        let point = points.row(facet);
        let reference = -normal.dot(&point);
        let outward_move = 1e-12
            * normal
                .iter()
                .zip(magnitude.iter().zip(&width))
                .zip(&point)
                .map(|((n, (x, w)), p)| n.abs() * (x + w) + n.abs() * p.abs())
                .sum::<f64>();
        reference + outward_move
    });
    LinearInequalities {
        matrix: normals.mapv(|value| -value),
        rhs,
    }
}

/// Return the box restricted to the given columns, in that order.
pub fn project_box(bounds: &DesignBox, columns: &[usize]) -> Result<DesignBox> {
    DesignBox::new(
        bounds.lower().select(Axis(0), columns),
        bounds.upper().select(Axis(0), columns),
    )
}

// ---------------------------------------------------------------------------------------------
// Preview: the stored designs without any search
// ---------------------------------------------------------------------------------------------

/// Responses of the stored start designs, evaluated without any search.
#[derive(Debug, Clone)]
pub struct StoredDesignPreview {
    /// Performance of each stored design, one product per row: thrust-to-weight ratio, hover time in minutes,
    /// speed in m/s, propeller clearance in metres, package size in inches.
    pub performance: Array2<f64>,
    /// Hull deficit of each component of each stored design, one product per row, in component order
    /// (motor, frame, controller, battery, propeller). A nonpositive deficit lies inside the catalogue hull.
    pub physical_feasibility: Array2<f64>,
}

/// Evaluate the stored start of each product with the quadrotor model (the preview of the study).
///
/// Inputs: `problem` gives the stored starts (`initial_designs`, one product per row), the payload of each
/// product, and the battery voltage; `catalogues` gives the five component hulls.
/// Output: two `(products, 5)` matrices, one product per row in product order. `performance` holds the
/// thrust-to-weight ratio, the hover time in minutes, the speed in m/s, the propeller clearance in metres, and the
/// package size in inches; `physical_feasibility` holds the hull deficit of each component in source units.
/// Each row is one call of `quadrotor_uav_model` with `QuadrotorConfig::new(payload)` and the battery voltage
/// of the problem.
///
/// The preview qualifies nothing: it checks no requirement, repairs no design, and draws no random number.
/// A stored design that misses a requirement or has a positive hull deficit is reported, not repaired.
/// [`UavStudyOptions::run_optimization`] false stops the study after this preview.
///
/// # Errors
///
/// `InvalidInput` from the model configuration or from a design that the model rejects.
pub fn preview_stored_designs(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
) -> Result<StoredDesignPreview> {
    let products = problem.variant_names.len();
    let mut performance = Array2::zeros((products, 5));
    let mut physical_feasibility = Array2::zeros((products, QuadrotorComponent::all().len()));
    for variant in 0..products {
        let start = problem
            .initial_designs
            .slice_axis(Axis(0), Slice::from(variant..variant + 1));
        let config = QuadrotorConfig::new(problem.payloads[variant])?
            .with_battery_voltage(problem.battery_voltage())?;
        let response = quadrotor_uav_model(start, &config, catalogues)?;
        performance
            .row_mut(variant)
            .assign(&response.performance().row(0));
        physical_feasibility
            .row_mut(variant)
            .assign(&response.physical_feasibility().row(0));
    }
    Ok(StoredDesignPreview {
        performance,
        physical_feasibility,
    })
}

// ---------------------------------------------------------------------------------------------
// Step 1: seeds
// ---------------------------------------------------------------------------------------------

/// Qualified seeds of step 1 and the search evidence of each product.
#[derive(Debug, Clone)]
pub struct SeedStep {
    /// One qualified seed per product, in product order.
    pub seeds: Array2<f64>,
    /// The complete seed search of each product: checks, repairs, counts, and time.
    pub searches: Vec<UavSeedSearchResult>,
    /// Wall-clock time of the step, in seconds.
    pub elapsed_seconds: f64,
}

/// Qualify one seed per product from its stored start (step 1).
///
/// Each stored start is checked first and repaired only when it fails; the repaired design is
/// checked again ([`uav_seed_search`]). All seeds are qualified before any later step runs.
///
/// # Errors
///
/// `Evaluation` that names the first product without a qualified seed, because every later step
/// needs all seeds. The repair is local, so such an error does not prove that no valid design
/// exists. The errors of the evaluator and of the seed search.
pub fn qualify_seeds(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    repair: &SeedRepairOptions,
) -> Result<SeedStep> {
    let started = Instant::now();
    let mut seeds = Array2::zeros((
        problem.variant_names.len(),
        problem.design_space.dimension(),
    ));
    let mut searches = Vec::new();
    let mut options = UavSeedSearchOptions::new(1, 1)?;
    options.repair = repair.clone();
    for (variant, name) in problem.variant_names.iter().enumerate() {
        let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
        let start = problem
            .initial_designs
            .slice_axis(Axis(0), Slice::from(variant..variant + 1));
        let search = uav_seed_search(
            &mut evaluator,
            &problem.design_space,
            UavSeedStarts::Samples(start),
            &options,
            None,
        )?;
        if !search.complete {
            return Err(DesignOptError::Evaluation(format!(
                "no qualified seed for product {name}; the study stops before any search"
            )));
        }
        seeds.row_mut(variant).assign(&search.seeds.row(0));
        searches.push(search);
    }
    Ok(SeedStep {
        seeds,
        searches,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------------------------
// Step 2: solution spaces
// ---------------------------------------------------------------------------------------------

/// Grow a box solution space around one seed with box SSO (step 2).
///
/// The search starts from the zero-volume box at the seed. `report_every` iterations, the
/// progress callback receives one line. Return the complete box SSO result. Its termination
/// reason, measure, and useful evidence describe sampled evidence only.
pub fn box_solution_space(
    evaluator: &mut impl DesignEvaluator,
    seed: ArrayView1<'_, f64>,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    rng: &mut (impl Rng + 'static),
    report_every: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<BoxOptimizationResult> {
    let initial = DesignBox::new(seed.to_owned(), seed.to_owned())?;
    let started = Instant::now();
    let mut observe = |record: &BoxIterationRecord| {
        if report_every > 0 && record.iteration.is_multiple_of(report_every) {
            progress(&format!(
                "    box {:?} iteration {}: purity {:.3}, valid rows {}, {:.1} s",
                record.phase,
                record.iteration,
                record.purity,
                record.number_joint,
                started.elapsed().as_secs_f64()
            ));
        }
        false
    };
    optimize_box_with(
        evaluator,
        &initial,
        domain,
        options,
        rng,
        &mut BoxSsoCallbacks {
            progress: Some(&mut observe),
            ..Default::default()
        },
    )
}

/// Grow a component solution space around one seed with component SSO (steps 2 and 4).
///
/// Each component region is planar: it is cut by planes inside its own coordinates. `layout` gives
/// the coordinates of each component in `domain`; step 2 uses `quadrotor_layout`, and step 4 uses
/// the A-space and B-space layouts. The regions start at the seed with zero volume.
/// `sso` and `planar` are the component SSO and planar region settings
/// (`UavStudyOptions::component_sso_options` and `planar_region_options`).
/// `report_every` iterations, the progress callback receives one line. Return the complete
/// component SSO result. [`component_solution_space_with`] also hands every iteration record to an
/// observer.
///
/// The regions come from a factory, so the planar settings apply. With fixed iteration counts,
/// this start behaves as a numeric seed: no geometry comparison decides a stop.
#[allow(
    clippy::too_many_arguments,
    reason = "The evaluator, seed, domain, layout, settings, stream, and progress are independent inputs."
)]
pub fn component_solution_space(
    evaluator: &mut impl DesignEvaluator,
    seed: ArrayView1<'_, f64>,
    domain: &DesignBox,
    layout: &ComponentLayout,
    sso: &ComponentSsoOptions,
    planar: &PlanarRegionOptions,
    rng: &mut (impl Rng + 'static),
    report_every: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<ComponentOptimizationResult> {
    component_solution_space_with(
        evaluator,
        seed,
        domain,
        layout,
        sso,
        planar,
        rng,
        report_every,
        progress,
        &mut |_| {},
    )
}

/// Grow a component solution space as [`component_solution_space`] does, and hand every iteration
/// record to `observe`.
///
/// Inputs: those of [`component_solution_space`], and `observe`, which receives each completed
/// iteration record of the component search, in iteration order, before the progress line of that
/// iteration. It sees every record, also without retained history (`retain_iterations` false),
/// because the progress callback of the component search sees every record. The observer cannot
/// stop the search. Output and errors: those of [`component_solution_space`]; the observer does not
/// change the result.
///
/// Step 4 uses the observer to assign the B-space work of each evaluation batch to its A-space
/// iteration (`EvaluationSeries`).
#[allow(
    clippy::too_many_arguments,
    reason = "The evaluator, seed, domain, layout, settings, stream, progress, and observer are independent inputs."
)]
pub fn component_solution_space_with(
    evaluator: &mut impl DesignEvaluator,
    seed: ArrayView1<'_, f64>,
    domain: &DesignBox,
    layout: &ComponentLayout,
    sso: &ComponentSsoOptions,
    planar: &PlanarRegionOptions,
    rng: &mut (impl Rng + 'static),
    report_every: usize,
    progress: &mut dyn FnMut(&str),
    observe: &mut dyn FnMut(&ComponentIterationRecord),
) -> Result<ComponentOptimizationResult> {
    let initial = DesignBox::new(seed.to_owned(), seed.to_owned())?;
    sso.validate_numeric_seed(&initial)?;
    let mut factory = |bounds: &DesignBox| -> RegionResult<Region> {
        Ok(Region::Planar(
            PlanarRegion::new(bounds.clone(), Vec::new())?.with_options(planar.clone())?,
        ))
    };
    let regions = initialize_component_regions_with_factories(
        &initial,
        domain,
        layout,
        &mut [&mut factory],
        &sso.trimming.geometry_work,
    )?;
    let started = Instant::now();
    let mut observe = |record: &ComponentIterationRecord| {
        observe(record);
        if report_every > 0 && record.iteration.is_multiple_of(report_every) {
            progress(&format!(
                "    component {:?} iteration {}: purity {:.3}, valid rows {}, {:.1} s",
                record.phase,
                record.iteration,
                record.purity,
                record.number_joint,
                started.elapsed().as_secs_f64()
            ));
        }
        false
    };
    optimize_components_with_callbacks(
        evaluator,
        &regions,
        domain,
        layout,
        sso,
        rng,
        &mut ComponentSsoCallbacks {
            progress: Some(&mut observe),
            ..Default::default()
        },
    )
}

/// Return the deficit evaluator of one product for the SSO searches: the normalized performance
/// deficits and the hull deficits of the quadrotor model.
pub fn product_design_evaluator<'a>(
    problem: &UavProblem,
    variant: usize,
    catalogues: &'a QuadrotorCatalogues,
) -> Result<impl DesignEvaluator + 'a> {
    let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
    Ok(
        move |designs: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
            Ok(evaluator.evaluate(designs)?.evaluation)
        },
    )
}

/// Box space and component space of one product (step 2).
///
/// Both searches keep their complete SSO results, so the convergence figures and later steps read
/// every signal and, with history, every iteration record. The component space is the planar
/// region of each component in `component_search.candidate_regions`; `product_solution_spaces`
/// checks that every region is planar. `SolutionSpaceStep::regions` copies these regions.
#[derive(Debug, Clone)]
pub struct ProductSolutionSpaces {
    /// Complete box SSO result. Its `candidate_box` is the box space of the product.
    pub box_search: BoxOptimizationResult,
    /// Wall-clock time of the box search, in seconds.
    pub box_seconds: f64,
    /// Complete component SSO result. Its `candidate_regions` hold the planar region of each component, in
    /// component order, in that component's coordinates; its `termination_reason`,
    /// `has_useful_retained_evidence`, `final_measure`, and `evaluated_rows` give the printed signals. The stop
    /// reason describes sampled evidence only.
    pub component_search: ComponentOptimizationResult,
    /// Wall-clock time of the component search, in seconds.
    pub component_seconds: f64,
}

/// Solution spaces of step 2, one entry per product in product order.
#[derive(Debug, Clone)]
pub struct SolutionSpaceStep {
    /// Box space and component space of each product.
    pub products: Vec<ProductSolutionSpaces>,
    /// Wall-clock time of the step, in seconds.
    pub elapsed_seconds: f64,
}

impl SolutionSpaceStep {
    /// Return the box space of each product, in product order.
    pub fn boxes(&self) -> Vec<DesignBox> {
        self.products
            .iter()
            .map(|product| product.box_search.candidate_box.clone())
            .collect()
    }

    /// Return copies of the component regions of each product as `regions[product][component]`, from
    /// `component_search.candidate_regions`.
    pub fn regions(&self) -> Vec<Vec<Region>> {
        self.products
            .iter()
            .map(|product| product.component_search.candidate_regions.clone())
            .collect()
    }
}

/// Grow a box space and a component space around the seed of each product (step 2).
///
/// `seeds` holds one qualified seed per product (step 1). For each product, the box search runs
/// first and the component search second, with one evaluator and the product stream
/// (`product_stream`). The progress callback receives the start and the result line
/// of each search and, every `report_every` iterations, one iteration line.
///
/// The products share only read-only data, and each draws from its own stream, so the results do
/// not depend on `options.workers`. With more than one worker, the products run on scoped threads,
/// and the progress block of a product prints when that product and every earlier one have ended.
/// This is [`solution_spaces_with`] with a product callback that does nothing.
///
/// # Errors
///
/// The first failed product stops the step with its error: the errors of the evaluator and the
/// searches, or `Evaluation` when a component search returns a region that is not planar.
pub fn solution_spaces(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    seeds: ArrayView2<'_, f64>,
    options: &UavStudyOptions,
    report_every: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<SolutionSpaceStep> {
    solution_spaces_with(
        problem,
        catalogues,
        seeds,
        options,
        report_every,
        progress,
        &mut |_, _| Ok(()),
    )
}

/// Grow the solution spaces of step 2 as [`solution_spaces`] does, and hand each finished product to `on_product`.
///
/// Inputs: those of [`solution_spaces`], and `on_product`, which receives the zero-based product index and the
/// finished searches of that product. Output: the step. The callback runs on the calling thread right after the
/// progress block of its product, in product order, also with more workers (the replay order of the progress
/// blocks). The binary writes the checkpoint of each product there, so a later failed product leaves the written
/// checkpoints in place. An `Err` from the callback stops the step with that error; with more workers, no later
/// product starts, and the running products end without printing. Errors: those of [`solution_spaces`] and of
/// `on_product`.
#[allow(
    clippy::too_many_arguments,
    reason = "The problem, catalogues, seeds, settings, report interval, progress, and product callback are independent inputs."
)]
pub fn solution_spaces_with(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    seeds: ArrayView2<'_, f64>,
    options: &UavStudyOptions,
    report_every: usize,
    progress: &mut dyn FnMut(&str),
    on_product: &mut dyn FnMut(usize, &ProductSolutionSpaces) -> Result<()>,
) -> Result<SolutionSpaceStep> {
    let started = Instant::now();
    let settings = UnitSettings::new(options);
    let mut products = Vec::with_capacity(problem.variant_names.len());
    // The products share only read-only inputs, and each draws from its own stream.
    for_each_with_progress(
        options.workers,
        problem.variant_names.len(),
        |variant, sink| {
            product_solution_spaces(
                problem,
                catalogues,
                seeds.row(variant),
                variant,
                &settings,
                report_every,
                // The sink fails only after the loop has stopped, and the loop then drops the line anyway.
                &mut |line| sink(line).unwrap_or(()),
            )
        },
        &mut |event| {
            match event {
                ProgressEvent::Line(line) => progress(line),
                ProgressEvent::Finished(variant, product) => {
                    on_product(variant, &product)?;
                    products.push(product);
                }
            }
            Ok(())
        },
    )?;
    Ok(SolutionSpaceStep {
        products,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Grow the box space and then the component space of one product from its seed (one item of step 2).
fn product_solution_spaces(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    seed: ArrayView1<'_, f64>,
    variant: usize,
    settings: &UnitSettings,
    report_every: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<ProductSolutionSpaces> {
    let name = &problem.variant_names[variant];
    let mut rng = product_stream(settings.random_seed, variant);
    let mut evaluator = product_design_evaluator(problem, variant, catalogues)?;
    let timer = Instant::now();
    progress(&format!("Step 2, {name}: box search"));
    let box_search = box_solution_space(
        &mut evaluator,
        seed,
        &problem.design_space,
        &settings.box_sso,
        &mut rng,
        report_every,
        progress,
    )?;
    let box_seconds = timer.elapsed().as_secs_f64();
    progress(&format!(
        "Step 2, {name}: box search {:?}; useful evidence {}; measure {:.4e}; model rows {}; {box_seconds:.1} s",
        box_search.termination_reason,
        box_search.has_useful_retained_evidence,
        box_search.final_measure,
        box_search.evaluated_rows,
    ));
    let timer = Instant::now();
    progress(&format!("Step 2, {name}: component search"));
    let component = component_solution_space(
        &mut evaluator,
        seed,
        &problem.design_space,
        &quadrotor_layout()?,
        &settings.component_sso,
        &settings.planar,
        &mut rng,
        report_every,
        progress,
    )?;
    let component_seconds = timer.elapsed().as_secs_f64();
    progress(&format!(
        "Step 2, {name}: component search {:?}; useful evidence {}; measure {}; model rows {}; {component_seconds:.1} s",
        component.termination_reason,
        component.has_useful_retained_evidence,
        component
            .final_measure
            .map_or("unavailable".to_string(), |value| format!("{value:.4e}")),
        component.evaluated_rows,
    ));
    // The later steps and the figures need planar regions (cuts inside the component coordinates).
    if !component
        .candidate_regions
        .iter()
        .all(|region| matches!(region, Region::Planar(_)))
    {
        return Err(DesignOptError::Evaluation(
            "the step 2 component search returned a region that is not planar".into(),
        ));
    }
    Ok(ProductSolutionSpaces {
        box_search,
        box_seconds,
        component_search: component,
        component_seconds,
    })
}

/// A native component region of a parallel step 6.
///
/// A dynamic region can hold callbacks that run only on their owner thread, so a parallel step 6
/// accepts only the four native variants. They hold owned data and single-thread caches, so they can
/// move to another thread.
#[derive(Clone)]
enum NativeRegion {
    BoundingBox(BoundingBoxRegion),
    ConvexHull(ConvexHullRegion),
    Planar(PlanarRegion),
    CornerRemoval(CornerRemovalRegion),
}

impl NativeRegion {
    /// Return the native form of `region`, or `None` for a dynamic region.
    fn from_region(region: &Region) -> Option<Self> {
        match region {
            Region::BoundingBox(region) => Some(Self::BoundingBox(region.clone())),
            Region::ConvexHull(region) => Some(Self::ConvexHull(region.clone())),
            Region::Planar(region) => Some(Self::Planar(region.clone())),
            Region::CornerRemoval(region) => Some(Self::CornerRemoval(region.clone())),
            Region::Dynamic(_) => None,
        }
    }

    /// Return the same region as a `Region` value.
    fn into_region(self) -> Region {
        match self {
            Self::BoundingBox(region) => Region::BoundingBox(region),
            Self::ConvexHull(region) => Region::ConvexHull(region),
            Self::Planar(region) => Region::Planar(region),
            Self::CornerRemoval(region) => Region::CornerRemoval(region),
        }
    }
}

/// Native copies of the component regions of every product, for the GA runs of a parallel step 6.
///
/// A native region can move to another thread, but its caches allow no shared use. A mutex makes
/// the copies shareable: a unit locks them only to clone the regions it reads, then works on its
/// own clones. A clone keeps the caches of its source, so it behaves as the source does.
struct NativeCopies(Mutex<Vec<Vec<NativeRegion>>>);

impl NativeCopies {
    /// Copy `regions[product][component]`. Return an input error for a dynamic region.
    fn new(regions: &[Vec<Region>]) -> Result<Self> {
        let copies = regions
            .iter()
            .map(|product| {
                product
                    .iter()
                    .map(|region| {
                        NativeRegion::from_region(region).ok_or_else(|| {
                            DesignOptError::InvalidInput(
                                "step 6 with more than one worker needs native component regions: a dynamic region can hold callbacks that run only on their owner thread, so use one worker".into(),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self(Mutex::new(copies)))
    }

    /// Return new clones of the region of component `index` of every product, in product order.
    fn component(&self, index: usize) -> Vec<Region> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|product| product[index].clone().into_region())
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Steps 3 and 6: the cost search of one assignment
// ---------------------------------------------------------------------------------------------

/// Cost search of one assignment: constrained pattern search, then SQP refinement.
///
/// Pattern search polls coordinate directions and keeps a feasible design before an infeasible
/// one. Then SQP with damped BFGS curvature and Armijo backtracking refines the pattern-search
/// design on a tightened problem. Each inequality `c(x) <= 0` becomes `c(x) + d <= 0`, and each
/// bound moves inward by `d` times its width. SQP accepts the tightened inequalities up to
/// `d/10`, so an accepted design meets each original inequality with a margin of at least `0.9*d`.
/// With `d = 0`, SQP uses the original problem and its default tolerance 1e-6.
///
/// The search returns the cheapest design that passed the exact check of the family search,
/// over every design that either phase evaluated. Without such a design it returns the
/// pattern-search design, which the family check then rejects. A reached allowance stops both
/// phases at once and keeps the designs found so far. The family search keeps its own reserve
/// of the allowance for the checks of the start and the returned design.
///
/// One family observation serves every repeated request for an equal design among the last
/// `2*n + 2` distinct observed designs, where `n` is the number of packed coordinates. In each
/// SQP iteration, the objective is requested at all finite-difference probes first, then the
/// constraints at the same probes. The line search then starts at the current iterate again, and
/// its finite-difference merit gradient probes the same designs away from the bounds. The kept
/// observations serve these repeats. The family callbacks are deterministic, so a kept observation equals a new one.
/// Fewer observations reach the family search, so its evaluation counts fall. With a finite
/// allowance, the saved observations let the search continue further.
#[derive(Debug, Clone)]
pub struct AssignmentCostSearch {
    /// Inward back-off `d` of the refinement, in the units of the inequalities. Nonnegative.
    pub backoff: f64,
    /// Pattern-search polls per packed coordinate. Default 100.
    pub polls_per_coordinate: usize,
    /// Largest number of SQP iterations of the refinement. Default 400.
    pub refinement_iterations: usize,
}

impl AssignmentCostSearch {
    /// Return the search with back-off `backoff`, 100 polls per coordinate, and 400 SQP iterations.
    pub fn new(backoff: f64) -> Self {
        Self {
            backoff,
            polls_per_coordinate: 100,
            refinement_iterations: 400,
        }
    }
}

/// Observation state shared by the two phases of one assignment cost search.
struct CostSearchState {
    /// The most recent distinct observations, oldest first, at most `capacity` of them.
    recent: VecDeque<FamilyTrial>,
    capacity: usize,
    best: Option<(FamilyTrial, &'static str)>,
    phase: &'static str,
    stopped: bool,
}

impl FamilyContinuousOptimizer for AssignmentCostSearch {
    /// Run pattern search, then the SQP refinement, through the exact family observations.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        _rng: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        let bounds = request.bounds;
        let start = request.initial_designs.first().cloned().ok_or_else(|| {
            DesignOptError::InvalidInput("the cost search needs one start".into())
        })?;
        let dimension = bounds.dimension();
        let evaluate = RefCell::new(evaluate);
        let state = RefCell::new(CostSearchState {
            recent: VecDeque::new(),
            capacity: 2 * dimension + 2,
            best: None,
            phase: "pattern-search",
            stopped: false,
        });
        // One family observation per distinct design. A repeated recent design reuses its trial.
        let observe = |point: ArrayView1<'_, f64>| -> Result<FamilyTrial> {
            if let Some(known) = state
                .borrow()
                .recent
                .iter()
                .rev()
                .find(|trial| trial.design.view() == point)
            {
                return Ok(known.clone());
            }
            let Some(trial) = (evaluate.borrow_mut())(point)? else {
                state.borrow_mut().stopped = true;
                return Err(DesignOptError::Evaluation(
                    "the cost-search allowance is reached".into(),
                ));
            };
            let mut current = state.borrow_mut();
            let phase = current.phase;
            if trial.feasible
                && current
                    .best
                    .as_ref()
                    .is_none_or(|(best, _)| trial.objective < best.objective)
            {
                current.best = Some((trial.clone(), phase));
            }
            if current.recent.len() == current.capacity {
                current.recent.pop_front();
            }
            current.recent.push_back(trial.clone());
            Ok(trial)
        };
        let first = match observe(start.view()) {
            Ok(trial) => trial,
            Err(_) if state.borrow().stopped => {
                return Ok(ContinuousOptimizerOutput {
                    proposal: None,
                    reported_iterations: Some(0),
                    detail: Some("the allowance ended the search before its start".into()),
                });
            }
            Err(error) => return Err(error),
        };
        let width = first.inequality.len();

        // Phase 1: pattern search on the original constraints, with a membership guard.
        let mut objective = |point: ArrayView1<'_, f64>| Ok(observe(point)?.objective);
        let mut residuals = |point: ArrayView1<'_, f64>| {
            let trial = observe(point)?;
            let mut values = trial.inequality.clone();
            values.push(if trial.violation.is_infinite() {
                1.0
            } else {
                -1.0
            });
            ConstraintResiduals::new(Array1::from_vec(values), Array1::zeros(0))
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(width + 1, 0, request.feasibility_tolerance)?,
        )?;
        let search = pattern_search_with_constraints(
            &mut objective,
            start.view(),
            bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                skip_ruled_out_constraints: false,
                search: PatternSearchOptions {
                    max_iterations: self.polls_per_coordinate * dimension.max(1),
                    max_evaluations: None,
                    retain_history: false,
                    ..Default::default()
                },
            },
            None,
        );
        let search = match search {
            Ok(result) => Some(result),
            Err(_) if state.borrow().stopped => None,
            Err(error) => return Err(error),
        };
        let pattern_point = search
            .as_ref()
            .map_or_else(|| start.clone(), |result| result.point.clone());
        let mut detail = match &search {
            Some(result) => format!(
                "pattern search {:?} after {} polls",
                result.status, result.n_iterations
            ),
            None => "pattern search stopped at the allowance".to_string(),
        };

        // Phase 2: SQP on the tightened problem from the pattern-search design.
        let mut refinement_iterations = 0;
        if !state.borrow().stopped && self.refinement_iterations > 0 {
            state.borrow_mut().phase = "refinement";
            let widths = bounds.lengths();
            let lower = bounds.lower() + &(&widths * self.backoff);
            let upper = bounds.upper() - &(&widths * self.backoff);
            let tightened = PointBounds::new(lower.clone(), upper.clone())?;
            let initial = Array1::from_shape_fn(dimension, |column| {
                pattern_point[column].clamp(lower[column], upper[column])
            });
            let backoff = self.backoff;
            let tolerance = if backoff > 0.0 {
                backoff / 10.0
            } else {
                DEFAULT_CONSTRAINT_TOLERANCE
            };
            let mut objective = |point: ArrayView1<'_, f64>| Ok(observe(point)?.objective);
            let mut residuals = |point: ArrayView1<'_, f64>| {
                let trial = observe(point)?;
                let values = trial.inequality.iter().map(|value| {
                    let finite = if value.is_infinite() {
                        value.signum()
                    } else {
                        *value
                    };
                    finite + backoff
                });
                ConstraintResiduals::new(Array1::from_iter(values), Array1::zeros(0))
            };
            let mut constraints = NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(width, 0, tolerance)?,
            )?;
            let mut settings = SqpOptions::default();
            settings.common.max_iterations = self.refinement_iterations;
            settings.hessian = SqpHessian::DampedBfgs;
            let line_search = BacktrackingOptions {
                sufficient_decrease_fraction: 1e-4,
                ..Default::default()
            };
            let mut backtracking = |merit: &mut dyn Objective,
                                    origin: ArrayView1<'_, f64>,
                                    direction: ArrayView1<'_, f64>,
                                    maximum_step: f64|
             -> Result<LineSearchResult> {
                backtracking_search(
                    merit,
                    origin,
                    direction,
                    maximum_step,
                    Some(&tightened),
                    None,
                    &line_search,
                    None,
                )
                .map(Into::into)
            };
            let refined = sequential_quadratic_programming_with_callbacks(
                &mut objective,
                initial.view(),
                &tightened,
                &mut constraints,
                &settings,
                &mut ConstrainedCallbacks {
                    line_search: Some(&mut backtracking),
                    ..Default::default()
                },
                None,
            );
            match refined {
                Ok(result) => {
                    refinement_iterations = result.n_iterations;
                    detail.push_str(&format!(
                        "; refinement {:?} after {} iterations",
                        result.status, result.n_iterations
                    ));
                }
                Err(_) if state.borrow().stopped => {
                    detail.push_str("; refinement stopped at the allowance");
                }
                // A failed refinement keeps the pattern-search evidence.
                Err(error) => detail.push_str(&format!("; refinement failed: {error}")),
            }
        }
        let state = state.into_inner();
        let proposal = match &state.best {
            Some((trial, phase)) => {
                detail.push_str(&format!("; returned the {phase} design"));
                trial.design.clone()
            }
            None => {
                detail.push_str("; no evaluated design passed the exact check");
                pattern_point
            }
        };
        Ok(ContinuousOptimizerOutput {
            proposal: Some(proposal),
            reported_iterations: Some(
                search.as_ref().map_or(0, |result| result.n_iterations) + refinement_iterations,
            ),
            detail: Some(detail),
        })
    }

    /// Return true: the search is repeatable. Pattern search and SQP draw no random number, and each
    /// call builds its own observation state, so the same request with the same family answers gives
    /// the same output. Shared GA runs (`optimize_product_family_runs`) need this declaration.
    fn is_repeatable(&self) -> bool {
        true
    }
}

/// Return the cheapest assignment of one family result with a finite verified cost.
/// With `unshared_only`, consider only the assignment that gives every product its own group.
/// Ties keep the first assignment. Return None when no such assignment exists.
pub fn cheapest_assignment(
    result: &FamilyOptimizationResult,
    unshared_only: bool,
) -> Option<(AssignmentScheme, Array1<f64>, f64)> {
    let mut best: Option<(AssignmentScheme, Array1<f64>, f64)> = None;
    let candidates = result.candidates.as_deref().unwrap_or_default();
    for candidate in candidates {
        let (Some(design), Some(cost)) = (&candidate.design, candidate.cost) else {
            continue;
        };
        if !cost.is_finite()
            || (unshared_only
                && candidate.assignment.number_of_groups() != candidate.assignment.groups().len())
        {
            continue;
        }
        if best.as_ref().is_none_or(|(_, _, current)| cost < *current) {
            best = Some((candidate.assignment.clone(), design.clone(), cost));
        }
    }
    best
}

/// Return the common-design settings of one commonality check: native SQP score search with an
/// allowance, the hull facet rows for the linear-program test, and the given tolerance.
fn commonality_options(
    rows: LinearInequalities,
    maximum_evaluations: Option<usize>,
    tolerance: f64,
) -> CommonDesignOptions {
    CommonDesignOptions {
        feasibility_tolerance: tolerance,
        search: ContinuousSearchOptions {
            method: ContinuousSearchMethod::SequentialQuadraticProgramming,
            maximum_evaluations,
            ..Default::default()
        },
        physical_linear_inequalities: Some(rows),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------------------------
// Step 3: product-family design
// ---------------------------------------------------------------------------------------------

/// Search the assignments of each component inside the box solution spaces (step 3).
///
/// Products can share a component design when their component intervals intersect; the common
/// region of a group is the intersection of its intervals. The search traverses every
/// assignment. An assignment with a disjoint group is certified infeasible. Each other
/// assignment is minimized inside its region, subject to the component hull, with the cost
/// search without back-off. Return one family result per component, in component order.
pub fn box_family_design(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    boxes: &[DesignBox],
    options: &UavStudyOptions,
    rng: &mut impl Rng,
) -> Result<Vec<FamilyOptimizationResult>> {
    let mut results = Vec::new();
    for component in QuadrotorComponent::all() {
        let hull = catalogues.hull(component);
        let columns = component_columns(component);
        let mut constraint = |design: ArrayView1<'_, f64>| hull_deficit(hull, design);
        let mut cost_search = AssignmentCostSearch::new(0.0);
        let family_options = FamilyOptimizationOptions {
            continuous: ContinuousSearchOptions {
                maximum_evaluations: options.family_maximum_evaluations,
                ..FamilyOptimizationOptions::default().continuous
            },
            feasibility_tolerance: options.constraint_tolerance,
            retain_candidates: true,
            ..Default::default()
        };
        results.push(optimize_product_family_with_execution(
            FamilyGeometry::Boxes {
                boxes,
                coordinates: &columns,
            },
            None,
            &family_options,
            rng,
            |design, assignment| assignment_cost(problem, component, design, assignment),
            Some(&mut constraint),
            None,
            &mut FamilyExecution {
                optimizer: Some(&mut cost_search),
                ..Default::default()
            },
        )?);
    }
    Ok(results)
}

/// Commonality evidence and the cost search of one component inside the component spaces.
#[derive(Debug, Clone)]
pub struct ComponentFamilySearch {
    /// Feasible, failed, and unresolved commonality patterns with witnesses and counts.
    pub commonality: CommonalityValidationResult,
    /// Feasible assignments built from the feasible patterns.
    pub assignments: Vec<AssignmentScheme>,
    /// Cost search of every feasible assignment.
    pub family: FamilyOptimizationResult,
}

/// Search the assignments of each listed component inside the component solution spaces (steps 3 and 4).
///
/// `regions[product][k]` holds the planar region of each product for `components[k]`, in that
/// component's coordinates. Step 3 lists all components; step 4 lists the shared components, then
/// the propeller. Return one search per listed component, in list order.
/// For each component the search runs three steps:
/// 1. It finds the feasible commonality patterns. A pattern is feasible when one design lies in
///    the region of every product of the pattern and inside the component hull. The check uses
///    the retained inside samples, a local score search, and then a linear-program test of the
///    planar regions and the hull facet rows. That test finds a witness or proves emptiness.
/// 2. It builds every assignment whose groups are feasible patterns. The witness of each group
///    is the start, and the common bounds of each group bound its design.
/// 3. It minimizes the cost of each assignment with the cost search and the back-off.
///
/// The commonality checks use the library tolerance 1e-6 on the hull deficit and the commonality
/// allowance. The cost searches use the study constraint tolerance.
pub fn component_family_design(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    regions: &[Vec<Region>],
    components: &[QuadrotorComponent],
    options: &UavStudyOptions,
    rng: &mut impl Rng,
) -> Result<Vec<ComponentFamilySearch>> {
    let mut results = Vec::new();
    for (index, &component) in components.iter().enumerate() {
        let hull = catalogues.hull(component);
        let domain = project_box(&problem.design_space, &component_columns(component))?;
        let references: Vec<&dyn CandidateRegion> = regions
            .iter()
            .map(|product| &product[index] as &dyn CandidateRegion)
            .collect();
        let mut check_constraint = |design: ArrayView1<'_, f64>| hull_deficit(hull, design);
        let commonality = validate_component_commonality(
            &references,
            None,
            &commonality_options(
                hull_rows(hull, &domain),
                Some(options.commonality_maximum_evaluations),
                CommonDesignOptions::default().feasibility_tolerance,
            ),
            &GroupingOptions::default(),
            rng,
            &mut GroupingExecution {
                common: CommonDesignExecution {
                    constraint: Some(&mut check_constraint),
                    ..Default::default()
                },
                finder: None,
            },
            None,
        )?;
        let assignments = restricted_assignment_schemes(
            &[references.len()],
            std::slice::from_ref(&commonality.patterns),
            AssignmentOrder::ByGroups,
            None,
        )?
        .schemes_by_component
        .remove(0);
        let mut prepared_assignments = BTreeMap::new();
        if !commonality.patterns.is_empty() {
            let stack = |rows: &[Array1<f64>]| -> Result<Array2<f64>> {
                let width = component.dimension();
                Array2::from_shape_vec(
                    (rows.len(), width),
                    rows.iter().flat_map(|row| row.iter().copied()).collect(),
                )
                .map_err(|error| DesignOptError::Numerical(error.to_string()))
            };
            let witnesses = stack(&commonality.designs)?;
            let lower = stack(&commonality.lower_bounds)?;
            let upper = stack(&commonality.upper_bounds)?;
            for assignment in &assignments {
                let pack = |values: &Array2<f64>| -> Result<Array1<f64>> {
                    vectors_for_assignment_scheme(assignment, &commonality.patterns, values.view())
                };
                prepared_assignments.insert(
                    assignment.clone(),
                    PreparedFamilyAssignment {
                        bounds: Some(DesignBox::new(pack(&lower)?, pack(&upper)?)?),
                        initial_design: Some(pack(&witnesses)?),
                        ..Default::default()
                    },
                );
            }
        }
        let mut cost_constraint = |design: ArrayView1<'_, f64>| hull_deficit(hull, design);
        let mut cost_search = AssignmentCostSearch::new(options.constraint_backoff);
        let family_options = FamilyOptimizationOptions {
            continuous: ContinuousSearchOptions {
                maximum_evaluations: options.family_maximum_evaluations,
                ..FamilyOptimizationOptions::default().continuous
            },
            feasibility_tolerance: options.constraint_tolerance,
            retain_candidates: true,
            ..Default::default()
        };
        let family = optimize_product_family_with_execution(
            FamilyGeometry::Components {
                regions: &references,
            },
            Some(&assignments),
            &family_options,
            rng,
            |design, assignment| assignment_cost(problem, component, design, assignment),
            Some(&mut cost_constraint),
            None,
            &mut FamilyExecution {
                prepared_assignments,
                optimizer: Some(&mut cost_search),
                ..Default::default()
            },
        )?;
        results.push(ComponentFamilySearch {
            commonality,
            assignments,
            family,
        });
    }
    Ok(results)
}

// ---------------------------------------------------------------------------------------------
// Step 4: solution-compensation spaces
// ---------------------------------------------------------------------------------------------

/// Return the A-space mask of the 13-variable design: true for the motor, frame, controller, and
/// battery coordinates (the early-decision variables), false for the propeller coordinates (the
/// late-decision, or compensation, variables of the B-space).
pub fn compensation_a_space_mask() -> Vec<bool> {
    (0..13)
        .map(|column| column < QuadrotorComponent::Propeller.first_column())
        .collect()
}

/// Start sampler that draws a Latin hypercube from the study stream.
struct LatinHypercubeStarts<'a, R: Rng>(&'a mut R);

impl<R: Rng> UavStartSampler for LatinHypercubeStarts<'_, R> {
    /// Return `count` Latin hypercube rows inside `bounds`.
    fn sample(&mut self, bounds: &DesignBox, count: usize) -> Result<Array2<f64>> {
        sample_latin_hypercube(bounds, count, self.0)
    }
}

/// Return whether one full design is valid for one product, with its deficits (performance first).
/// A design outside the bounds or with a nonfinite value returns `(false, None)` without evaluation.
fn product_design_check(
    evaluator: &mut dyn UavSeedEvaluator,
    design: ArrayView1<'_, f64>,
    bounds: &DesignBox,
) -> Result<(bool, Option<Array1<f64>>)> {
    if design.len() != bounds.dimension()
        || design.iter().enumerate().any(|(column, value)| {
            !value.is_finite() || *value < bounds.lower()[column] || *value > bounds.upper()[column]
        })
    {
        return Ok((false, None));
    }
    let evaluation = evaluator.evaluate(design.insert_axis(Axis(0)))?.evaluation;
    let residual = Array1::from_iter(
        evaluation
            .performance_deficit()
            .row(0)
            .iter()
            .chain(evaluation.physical_feasibility_deficit().row(0).iter())
            .copied(),
    );
    Ok((residual.iter().all(|value| *value <= 0.0), Some(residual)))
}

/// Evidence of the full-design recovery of one propeller start.
#[derive(Debug, Clone)]
pub struct PropellerRecovery {
    /// Full design that the recovery search returned.
    pub candidate: Array1<f64>,
    /// Whether that design is valid.
    pub valid: bool,
    /// Its deficits, performance first, or None for a preliminary rejection.
    pub residual: Option<Array1<f64>>,
    /// The candidate with the shared (A-space) coordinates restored.
    pub fixed_shared_candidate: Array1<f64>,
    /// Whether the candidate with restored shared coordinates is valid.
    pub fixed_shared_valid: bool,
    /// Whether the recovery changed a shared coordinate.
    pub shared_changed: bool,
    /// Complete pattern-search result of the recovery.
    pub search: ConstrainedPatternSearchResult,
}

/// Results of the optional solution-compensation step 4.
#[derive(Debug, Clone)]
pub struct CompensationStudy {
    /// Full-design seed search of each product. Its seeds start the B-space searches.
    pub seed_searches: Vec<UavSeedSearchResult>,
    /// A-space component search of each product (motor, frame, controller, and battery regions).
    pub shared_spaces: Vec<ComponentOptimizationResult>,
    /// B-space work of each A-space iteration, one series per product (see [`EvaluationSeries`]). Each A-space
    /// row needs one B-space search.
    pub evaluation_series: Vec<EvaluationSeries>,
    /// Family searches of the shared components, in component order.
    pub shared_families: Vec<ComponentFamilySearch>,
    /// Cheapest shared design (A-space coordinates) of each product, one per row.
    pub shared_designs: Array2<f64>,
    /// Propeller seed search of each product with its shared design fixed.
    pub propeller_seed_searches: Vec<UavSeedSearchResult>,
    /// Full-design recovery of each product, when its propeller seed search found no seed.
    pub recoveries: Vec<Option<PropellerRecovery>>,
    /// Qualified propeller start of each product, one per row.
    pub propeller_starts: Array2<f64>,
    /// B-space (propeller) component search of each product.
    pub propeller_spaces: Vec<ComponentOptimizationResult>,
    /// Family search of the propeller inside the B-space regions.
    pub propeller_family: ComponentFamilySearch,
    /// Wall-clock time of the step, in seconds.
    pub elapsed_seconds: f64,
}

/// B-space work of the A-space iterations of one product (step 4): the base-model rows that the B-space
/// searches of each A-space iteration evaluated.
///
/// An unavailable count is `None`, never zero: an iteration whose count is missing is a gap of the series, and
/// a series without any count has no subtotal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluationSeries {
    /// Base-model rows of the B-space searches of each A-space iteration, in iteration order; `None` when a batch of
    /// that iteration reported no count.
    pub iteration_evaluations: Vec<Option<usize>>,
    /// Sum of every available batch count; `None` without any count.
    pub observed_subtotal: Option<usize>,
    /// Zero-based index of the last exploration iteration; `None` without one.
    pub exploration_end: Option<usize>,
}

impl EvaluationSeries {
    /// Build the series from the batch counts and the phase of each iteration.
    ///
    /// `batches[i]` holds the count of each evaluation batch of iteration `i` (`None` for a batch
    /// without a count), and `phases[i]` the phase of iteration `i`. The count of iteration `i` is
    /// the sum of its batch counts when every batch has one, `None` otherwise, and `Some(0)` for an
    /// iteration without batches. `observed_subtotal` sums every available batch count, also of
    /// iterations with a missing count. `exploration_end` is the last index whose phase is
    /// exploration.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `batches` and `phases` differ in length; `Numerical` when a sum
    /// overflows `usize`.
    pub fn from_iterations(
        batches: &[Vec<Option<usize>>],
        phases: &[OptimizationPhase],
    ) -> Result<Self> {
        if batches.len() != phases.len() {
            return Err(DesignOptError::InvalidInput(
                "every iteration needs its batch counts and its phase".into(),
            ));
        }
        let overflow =
            || DesignOptError::Numerical("evaluation counts exceed the usize range".into());
        let mut observed_subtotal: Option<usize> = None;
        let mut iteration_evaluations = Vec::with_capacity(batches.len());
        for iteration in batches {
            let mut count = Some(0_usize);
            for batch in iteration {
                match batch {
                    Some(rows) => {
                        observed_subtotal = Some(
                            observed_subtotal
                                .unwrap_or(0)
                                .checked_add(*rows)
                                .ok_or_else(overflow)?,
                        );
                        count = match count {
                            Some(total) => Some(total.checked_add(*rows).ok_or_else(overflow)?),
                            None => None,
                        };
                    }
                    None => count = None,
                }
            }
            iteration_evaluations.push(count);
        }
        Ok(Self {
            iteration_evaluations,
            observed_subtotal,
            exploration_end: phases
                .iter()
                .rposition(|phase| *phase == OptimizationPhase::Exploration),
        })
    }
}

impl CompensationStudy {
    /// Return the family result of each component in component order: the shared components, then the propeller.
    pub fn families(&self) -> Vec<&FamilyOptimizationResult> {
        self.shared_families
            .iter()
            .map(|search| &search.family)
            .chain(std::iter::once(&self.propeller_family.family))
            .collect()
    }
}

/// Develop solution-compensation spaces and their product family (optional step 4).
///
/// The A-space holds the early-decision variables: the shared motor, frame, controller, and battery
/// coordinates. The B-space holds the late-decision (compensation) variables: the propeller
/// coordinates, which stay free for each product. A solution-compensation space holds the A-space
/// designs for which a B-space design makes the full design valid. The step runs four parts:
/// 1. For each product, a seed search from Latin hypercube starts collects qualified full designs.
///    They start the B-space searches. Component SSO then grows A-space regions. A bounded B-space
///    search (`CompensationEvaluator`) evaluates each A-space sample, and the sample is accepted when
///    the search finds a propeller design that makes the full design valid.
/// 2. The family search of step 3 runs on the four shared components.
/// 3. For each product, the cheapest shared design is fixed, and a seed search looks for a qualified
///    propeller start. Without one, a full-design recovery minimizes the change of the shared
///    coordinates. The step keeps the recovery only when it is also valid with the shared coordinates
///    restored. Component SSO then grows the propeller (B-space) region from that start, each time
///    from a new generator `ChaCha8Rng::seed_from_u64(random_seed)`, so every product sees the same
///    random sequence. The seed searches of parts 1 and 3 and the A-space searches draw from `rng`.
/// 4. The family search runs on the propeller regions.
///
/// `seeds` holds the qualified seed of each product (step 1).
///
/// An accepted A-space label is verified by a found propeller design, but a rejected label can be a
/// search miss. Each A-space sample costs one B-space search of up to
/// `compensation_maximum_evaluations` callback rows, so this step costs far more than step 2.
///
/// # Errors
///
/// `Evaluation` when a shared component has no finite family cost, when a product has only a
/// recovery that changes shared components (such a change would need a new family search), or
/// when a product has no qualified propeller start. The errors of the evaluators and the searches.
#[allow(
    clippy::too_many_arguments,
    reason = "The problem, catalogues, seeds, settings, stream, and progress are independent inputs."
)]
pub fn compensation_study(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    seeds: ArrayView2<'_, f64>,
    options: &UavStudyOptions,
    rng: &mut (impl Rng + 'static),
    report_every: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<CompensationStudy> {
    let started = Instant::now();
    let products = problem.variant_names.len();
    let dimension = problem.design_space.dimension();
    let mask = compensation_a_space_mask();
    let a_indices: Vec<usize> = (0..dimension).filter(|&column| mask[column]).collect();
    let b_indices: Vec<usize> = (0..dimension).filter(|&column| !mask[column]).collect();
    let shared_components = [
        QuadrotorComponent::Motor,
        QuadrotorComponent::Frame,
        QuadrotorComponent::Esc,
        QuadrotorComponent::Battery,
    ];
    // B-space search: native SQP with the step allowance and the objective tolerance 1e-2.
    let mut solver = SqpOptions::default();
    solver.common.max_evaluations = Some(options.compensation_maximum_evaluations);
    solver.objective_tolerance = 1e-2;

    // Part 1: A-space component regions, each A-space sample evaluated by a B-space search.
    let mut seed_searches = Vec::new();
    let mut shared_spaces = Vec::new();
    let mut evaluation_series = Vec::new();
    for (variant, name) in problem.variant_names.iter().enumerate() {
        progress(&format!("  compensation {name}: full-design seeds"));
        let mut seed_options = UavSeedSearchOptions::new(
            options
                .compensation_seed_maximum_attempts
                .unwrap_or(10 * dimension),
            dimension,
        )?;
        seed_options.repair = options.seed_repair.clone();
        let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
        let search = uav_seed_search(
            &mut evaluator,
            &problem.design_space,
            UavSeedStarts::Sampler(&mut LatinHypercubeStarts(&mut *rng)),
            &seed_options,
            None,
        )?;
        let space = CompensationSpace::new(
            mask.clone(),
            problem.design_space.lower().clone(),
            problem.design_space.upper().clone(),
        )?;
        let settings = CompensationOptions {
            initial_design: Some(seeds.row(variant).to_owned()),
            use_center: false,
            append_new_closest: true,
            maximum_closest: Some(1),
            maximum_optimizations: None,
            include_invalid_in_closest: false,
            distance: CompensationDistancePolicy::Supplied(DistanceMetric::Chebyshev),
            component_index: Some(
                QuadrotorComponent::all()
                    .iter()
                    .map(|component| component_columns(*component))
                    .collect(),
            ),
            ..Default::default()
        };
        let mut compensation = CompensationEvaluator::with_optimizer(
            product_design_evaluator(problem, variant, catalogues)?,
            space,
            settings,
            SequentialCompensationOptimizer::new(solver.clone())?,
        )?;
        if search.seeds.nrows() > 0 {
            compensation.set_precomputed_designs(search.seeds.view())?;
        }
        let a_domain = DesignBox::new(
            problem.design_space.lower().select(Axis(0), &a_indices),
            problem.design_space.upper().select(Axis(0), &a_indices),
        )?;
        let a_initial = seeds.row(variant).select(Axis(0), &a_indices);
        let layout = ComponentLayout::new(
            compensation.a_space_component_index().to_vec(),
            a_indices.len(),
        )?;
        // Each evaluation batch adds its B-space count (None without diagnostics) to the pending batches; each
        // iteration record then takes the pending batches, so every batch belongs to the iteration of the next
        // record. Batches after the last record belong to no iteration.
        let pending: RefCell<Vec<Option<usize>>> = RefCell::new(Vec::new());
        let mut counted = |designs: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
            let evaluation = compensation.evaluate(designs)?;
            pending.borrow_mut().push(
                compensation
                    .diagnostics()
                    .map(|diagnostics| diagnostics.number_of_evaluations),
            );
            Ok(evaluation)
        };
        let mut batches = Vec::new();
        let mut phases = Vec::new();
        let mut observe = |record: &ComponentIterationRecord| {
            batches.push(std::mem::take(&mut *pending.borrow_mut()));
            phases.push(record.phase);
        };
        progress(&format!("  compensation {name}: A-space component search"));
        let result = component_solution_space_with(
            &mut counted,
            a_initial.view(),
            &a_domain,
            &layout,
            &options.component_sso_options(),
            &options.planar_region_options(),
            rng,
            report_every,
            progress,
            &mut observe,
        )?;
        let series = EvaluationSeries::from_iterations(&batches, &phases)?;
        progress(&format!(
            "  compensation {name}: A-space search {:?}; useful evidence {}; B-space model rows {}",
            result.termination_reason,
            result.has_useful_retained_evidence,
            series
                .observed_subtotal
                .map_or("unavailable".to_string(), |rows| rows.to_string())
        ));
        seed_searches.push(search);
        shared_spaces.push(result);
        evaluation_series.push(series);
    }

    // Part 2: family of the shared components inside the A-space regions.
    let shared_regions: Vec<Vec<Region>> = shared_spaces
        .iter()
        .map(|result| result.candidate_regions.clone())
        .collect();
    let shared_families = component_family_design(
        problem,
        catalogues,
        &shared_regions,
        &shared_components,
        options,
        rng,
    )?;
    let mut shared_designs = Array2::zeros((products, a_indices.len()));
    for (search, component) in shared_families.iter().zip(shared_components) {
        let Some((assignment, packed, _)) = cheapest_assignment(&search.family, false) else {
            return Err(DesignOptError::Evaluation(format!(
                "compensation: the shared {component:?} has no finite family cost"
            )));
        };
        let width = component.dimension();
        for product in 0..products {
            let group = assignment.groups()[product];
            for (local, column) in component_columns(component).into_iter().enumerate() {
                shared_designs[[product, column]] = packed[group * width + local];
            }
        }
    }

    // Part 3: propeller start and B-space region of each product, with the shared design fixed.
    let b_domain = DesignBox::new(
        problem.design_space.lower().select(Axis(0), &b_indices),
        problem.design_space.upper().select(Axis(0), &b_indices),
    )?;
    let b_layout = ComponentLayout::new(vec![(0..b_indices.len()).collect()], b_indices.len())?;
    let mut propeller_seed_searches = Vec::new();
    let mut recoveries = Vec::new();
    let mut propeller_starts = Array2::zeros((products, b_indices.len()));
    let mut propeller_spaces = Vec::new();
    for (variant, name) in problem.variant_names.iter().enumerate() {
        let shared = shared_designs.row(variant).to_owned();
        // The A-space coordinates come first in the quadrotor column order.
        let full = |b_rows: ArrayView2<'_, f64>| {
            Array2::from_shape_fn((b_rows.nrows(), dimension), |(row, column)| {
                if mask[column] {
                    shared[column]
                } else {
                    b_rows[[row, column - a_indices.len()]]
                }
            })
        };
        let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
        let mut b_evaluator = |b_rows: ArrayView2<'_, f64>| evaluator.evaluate(full(b_rows).view());
        let mut seed_options = UavSeedSearchOptions::new(
            options
                .compensation_seed_maximum_attempts
                .unwrap_or(10 * b_indices.len()),
            1,
        )?;
        seed_options.repair = options.seed_repair.clone();
        let search = uav_seed_search(
            &mut b_evaluator,
            &b_domain,
            UavSeedStarts::Sampler(&mut LatinHypercubeStarts(&mut *rng)),
            &seed_options,
            None,
        )?;
        let mut recovery = None;
        let start = if search.complete {
            search.seeds.row(0).to_owned()
        } else {
            progress(&format!(
                "  compensation {name}: no valid propeller start; searching a full-design recovery near the shared design"
            ));
            let b_start = search
                .best_candidate
                .clone()
                .unwrap_or_else(|| (b_domain.lower() + b_domain.upper()) * 0.5);
            let record = propeller_recovery(
                problem,
                catalogues,
                variant,
                shared.view(),
                b_start.view(),
                &a_indices,
                options,
            )?;
            let start = if record.fixed_shared_valid {
                record.fixed_shared_candidate.select(Axis(0), &b_indices)
            } else if record.valid && record.shared_changed {
                return Err(DesignOptError::Evaluation(format!(
                    "compensation: product {name} has only a recovery that changes shared components; the family would need a new search"
                )));
            } else {
                return Err(DesignOptError::Evaluation(format!(
                    "compensation: no qualified propeller start or recovery for product {name}"
                )));
            };
            recovery = Some(record);
            start
        };
        propeller_starts.row_mut(variant).assign(&start);
        let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
        let mut b_model = |b_rows: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
            Ok(evaluator.evaluate(full(b_rows).view())?.evaluation)
        };
        progress(&format!(
            "  compensation {name}: propeller (B-space) component search"
        ));
        let result = component_solution_space(
            &mut b_model,
            start.view(),
            &b_domain,
            &b_layout,
            &options.component_sso_options(),
            &options.planar_region_options(),
            &mut ChaCha8Rng::seed_from_u64(options.random_seed),
            report_every,
            progress,
        )?;
        propeller_seed_searches.push(search);
        recoveries.push(recovery);
        propeller_spaces.push(result);
    }

    // Part 4: family of the propeller inside the B-space regions.
    let propeller_regions: Vec<Vec<Region>> = propeller_spaces
        .iter()
        .map(|result| result.candidate_regions.clone())
        .collect();
    let propeller_family = component_family_design(
        problem,
        catalogues,
        &propeller_regions,
        &[QuadrotorComponent::Propeller],
        options,
        rng,
    )?
    .remove(0);
    Ok(CompensationStudy {
        seed_searches,
        shared_spaces,
        evaluation_series,
        shared_families,
        shared_designs,
        propeller_seed_searches,
        recoveries,
        propeller_starts,
        propeller_spaces,
        propeller_family,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Search a full design near the shared design of one product whose propeller seed search failed.
///
/// Constrained pattern search minimizes the squared change of the shared coordinates, each divided by
/// its bound width, subject to every normalized deficit being nonpositive. It starts from the shared
/// design with the propeller start, and its allowance is `recovery_maximum_evaluations` callback rows.
/// The candidate is checked as it is, and again with the shared coordinates restored. Only the
/// restored check can give a start that keeps the family valid.
fn propeller_recovery(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    variant: usize,
    shared: ArrayView1<'_, f64>,
    b_start: ArrayView1<'_, f64>,
    a_indices: &[usize],
    options: &UavStudyOptions,
) -> Result<PropellerRecovery> {
    let dimension = problem.design_space.dimension();
    let mut initial = Array1::zeros(dimension);
    for column in 0..dimension {
        initial[column] = if column < a_indices.len() {
            shared[column]
        } else {
            b_start[column - a_indices.len()]
        };
    }
    let widths = problem.design_space.lengths();
    let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
    let width = product_design_check(&mut evaluator, initial.view(), &problem.design_space)?
        .1
        .as_ref()
        .map_or(0, Array1::len);
    let mut objective = |design: ArrayView1<'_, f64>| {
        Ok(a_indices
            .iter()
            .map(|&column| {
                let scale = if widths[column] > 0.0 {
                    widths[column]
                } else {
                    1.0
                };
                ((design[column] - shared[column]) / scale).powi(2)
            })
            .sum::<f64>())
    };
    let mut residuals = |design: ArrayView1<'_, f64>| {
        let evaluation = evaluator.evaluate(design.insert_axis(Axis(0)))?.evaluation;
        ConstraintResiduals::new(
            Array1::from_iter(
                evaluation
                    .performance_deficit()
                    .row(0)
                    .iter()
                    .chain(evaluation.physical_feasibility_deficit().row(0).iter())
                    .copied(),
            ),
            Array1::zeros(0),
        )
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(width, 0, options.constraint_tolerance)?,
    )?;
    let search = pattern_search_with_constraints(
        &mut objective,
        initial.view(),
        &problem.design_space,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            skip_ruled_out_constraints: false,
            search: PatternSearchOptions {
                max_iterations: 100 * dimension,
                max_evaluations: Some(options.recovery_maximum_evaluations),
                retain_history: false,
                ..Default::default()
            },
        },
        None,
    )?;
    let candidate = search.point.clone();
    let mut evaluator = uav_variant_evaluator(problem, variant, catalogues)?;
    let (valid, residual) =
        product_design_check(&mut evaluator, candidate.view(), &problem.design_space)?;
    let mut fixed_shared_candidate = candidate.clone();
    let mut shared_changed = false;
    for &column in a_indices {
        shared_changed |= candidate[column] != shared[column];
        fixed_shared_candidate[column] = shared[column];
    }
    let (fixed_shared_valid, _) = product_design_check(
        &mut evaluator,
        fixed_shared_candidate.view(),
        &problem.design_space,
    )?;
    Ok(PropellerRecovery {
        candidate,
        valid,
        residual,
        fixed_shared_candidate,
        fixed_shared_valid,
        shared_changed,
        search,
    })
}

// ---------------------------------------------------------------------------------------------
// Step 5: commonality heuristic
// ---------------------------------------------------------------------------------------------

/// Estimate the smallest number of designs of each component with a clique cover (step 5).
///
/// A clique is a group of products that are pairwise compatible. The cover still verifies one
/// common design for each group, with the same checks, hull rows, and allowance as step 3.
/// The result is an estimate: it does not prove that fewer designs are impossible.
pub fn commonality_heuristic(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    regions: &[Vec<Region>],
    options: &UavStudyOptions,
    rng: &mut impl Rng,
) -> Result<Vec<GroupingResult>> {
    let mut results = Vec::new();
    for component in QuadrotorComponent::all() {
        let index = component.output_column();
        let hull = catalogues.hull(component);
        let domain = project_box(&problem.design_space, &component_columns(component))?;
        let references: Vec<&dyn CandidateRegion> = regions
            .iter()
            .map(|product| &product[index] as &dyn CandidateRegion)
            .collect();
        let mut constraint = |design: ArrayView1<'_, f64>| hull_deficit(hull, design);
        results.push(clique_compatible_groups(
            &references,
            CliqueSelectionMethod::Auto,
            &commonality_options(
                hull_rows(hull, &domain),
                Some(options.commonality_maximum_evaluations),
                CommonDesignOptions::default().feasibility_tolerance,
            ),
            &GroupingOptions::default(),
            rng,
            &mut GroupingExecution {
                common: CommonDesignExecution {
                    constraint: Some(&mut constraint),
                    ..Default::default()
                },
                finder: None,
            },
            None,
        )?);
    }
    Ok(results)
}

// ---------------------------------------------------------------------------------------------
// Step 6: metaheuristic study
// ---------------------------------------------------------------------------------------------

/// One GA run of one component.
#[derive(Debug, Clone)]
pub struct MetaheuristicRun {
    /// Best assignment of the run with a verified design, or None.
    pub assignment: Option<AssignmentScheme>,
    /// Packed group designs of that assignment, or None.
    pub design: Option<Array1<f64>>,
    /// Verified cost of that assignment, or None when the run found no finite cost.
    pub cost: Option<f64>,
    /// Distinct assignments with a verified finite cost that the run solved.
    pub finite_cost_assignments: usize,
    /// Wall-clock time of the run, in seconds.
    pub elapsed_seconds: f64,
    /// Complete family result of the run, with candidates when the study keeps its history.
    pub result: FamilyOptimizationResult,
}

/// Minimum, quartiles, median, maximum, and interquartile range of observed values.
#[derive(Debug, Clone, Copy)]
pub struct QuartileSummary {
    /// Smallest value.
    pub minimum: f64,
    /// 25th percentile.
    pub quartile1: f64,
    /// 50th percentile.
    pub median: f64,
    /// 75th percentile.
    pub quartile3: f64,
    /// Largest value.
    pub maximum: f64,
    /// `quartile3 - quartile1`.
    pub interquartile_range: f64,
}

/// Return the `p`-th percentile (`p` in `[0,100]`) of nonempty finite values.
///
/// Sorted value `i` (one-based) sits at percentile `100*(i-0.5)/n`. A percentile between two such
/// positions interpolates linearly, and a percentile outside them takes the nearest extreme.
pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let position = n as f64 * p / 100.0 + 0.5;
    if position <= 1.0 {
        return Some(sorted[0]);
    }
    if position >= n as f64 {
        return Some(sorted[n - 1]);
    }
    let below = position.floor();
    let fraction = position - below;
    let index = below as usize - 1;
    Some(sorted[index] + fraction * (sorted[index + 1] - sorted[index]))
}

/// Return the quartile summary of nonempty finite values, or None.
pub fn quartile_summary(values: &[f64]) -> Option<QuartileSummary> {
    let quartile1 = percentile(values, 25.0)?;
    let median = percentile(values, 50.0)?;
    let quartile3 = percentile(values, 75.0)?;
    Some(QuartileSummary {
        minimum: values.iter().copied().fold(f64::INFINITY, f64::min),
        quartile1,
        median,
        quartile3,
        maximum: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        interquartile_range: quartile3 - quartile1,
    })
}

/// Comparison of the finite run costs with the exhaustive cost of step 3.
#[derive(Debug, Clone, Copy)]
pub struct ExhaustiveGap {
    /// Runs whose cost lies within the tolerance of the exhaustive cost.
    pub hits: usize,
    /// Tolerance `1e-8*max(1,|exhaustive cost|)`.
    pub tolerance: f64,
    /// Median relative gap, in percent. A negative gap beats the exhaustive search.
    pub median_gap_percent: f64,
    /// 95th percentile of the relative gap, in percent.
    pub percentile95_gap_percent: f64,
    /// Largest relative gap, in percent.
    pub worst_gap_percent: f64,
}

/// Summary of the GA runs of one component.
#[derive(Debug, Clone)]
pub struct RunStatistics {
    /// Run indices from best to worst.
    pub ranked_runs: Vec<usize>,
    /// Run at the median rank.
    pub median_run: usize,
    /// Run at the worst rank.
    pub worst_run: usize,
    /// Runs with a finite cost.
    pub finite_runs: usize,
    /// Smallest finite run cost, or None.
    pub best_cost: Option<f64>,
    /// Runs within `1e-8*max(1,|best|)` of the best cost.
    pub best_cost_hits: usize,
    /// Quartiles of the finite run costs, or None.
    pub cost_summary: Option<QuartileSummary>,
    /// Quartiles of the run times, in seconds.
    pub runtime_summary: Option<QuartileSummary>,
    /// Total run time, in seconds.
    pub total_runtime_seconds: f64,
    /// Distinct assignments of the finite runs, or None.
    pub distinct_assignments: Option<usize>,
    /// Most frequent assignment of the finite runs and its count. Ties keep the earliest run.
    pub most_frequent_assignment: Option<(AssignmentScheme, usize)>,
    /// Comparison with the exhaustive cost, or None when either cost is unavailable.
    pub exhaustive_gap: Option<ExhaustiveGap>,
}

/// GA runs of one component and their summary.
#[derive(Debug, Clone)]
pub struct ComponentMetaheuristic {
    /// Every run, in run order.
    pub runs: Vec<MetaheuristicRun>,
    /// Index of the best-ranked run.
    pub best_run: usize,
    /// Ranks, hit counts, quartiles, diversity, and the exhaustive comparison.
    pub statistics: RunStatistics,
}

/// Return run indices from best to worst.
///
/// Costs within `1e-8*max(1,|best|)` of the best finite cost rank as equal. Equal costs prefer
/// fewer finite-cost assignments, then the earlier run. Unavailable costs rank last.
pub fn rank_runs(costs: &[Option<f64>], finite_cost_assignments: &[usize]) -> Vec<usize> {
    let finite: Vec<f64> = costs
        .iter()
        .map(|cost| {
            cost.filter(|value| value.is_finite())
                .unwrap_or(f64::INFINITY)
        })
        .collect();
    let minimum = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let tolerance = 1e-8 * minimum.abs().max(1.0);
    let keys: Vec<f64> = finite
        .iter()
        .map(|value| {
            if minimum.is_finite() && (value - minimum).abs() <= tolerance {
                minimum
            } else {
                *value
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..costs.len()).collect();
    order.sort_by(|a, b| {
        keys[*a]
            .total_cmp(&keys[*b])
            .then(finite_cost_assignments[*a].cmp(&finite_cost_assignments[*b]))
            .then(a.cmp(b))
    });
    order
}

/// Summarize the runs of one component against the exhaustive cost of step 3.
pub fn run_statistics(runs: &[MetaheuristicRun], exhaustive_cost: Option<f64>) -> RunStatistics {
    let costs: Vec<Option<f64>> = runs.iter().map(|run| run.cost).collect();
    let counts: Vec<usize> = runs.iter().map(|run| run.finite_cost_assignments).collect();
    let ranked = rank_runs(&costs, &counts);
    let finite: Vec<f64> = costs
        .iter()
        .flatten()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    let best_cost = finite.iter().copied().reduce(f64::min);
    let best_cost_hits = best_cost.map_or(0, |best| {
        let tolerance = 1e-8 * best.abs().max(1.0);
        finite
            .iter()
            .filter(|value| (*value - best).abs() <= tolerance)
            .count()
    });
    let runtimes: Vec<f64> = runs.iter().map(|run| run.elapsed_seconds).collect();
    let mut frequency: Vec<(AssignmentScheme, usize)> = Vec::new();
    for run in runs
        .iter()
        .filter(|run| run.cost.is_some_and(f64::is_finite))
    {
        if let Some(assignment) = &run.assignment {
            match frequency.iter_mut().find(|(known, _)| known == assignment) {
                Some((_, count)) => *count += 1,
                None => frequency.push((assignment.clone(), 1)),
            }
        }
    }
    let most_frequent = frequency
        .iter()
        .fold(
            None::<&(AssignmentScheme, usize)>,
            |best, entry| match best {
                Some(current) if current.1 >= entry.1 => Some(current),
                _ => Some(entry),
            },
        )
        .cloned();
    let exhaustive_gap = exhaustive_cost
        .filter(|cost| cost.is_finite() && !finite.is_empty())
        .map(|reference| {
            let tolerance = 1e-8 * reference.abs().max(1.0);
            let gaps: Vec<f64> = finite
                .iter()
                .map(|cost| 100.0 * (cost - reference) / reference.abs().max(f64::EPSILON))
                .collect();
            ExhaustiveGap {
                hits: finite
                    .iter()
                    .filter(|cost| (*cost - reference).abs() <= tolerance)
                    .count(),
                tolerance,
                median_gap_percent: percentile(&gaps, 50.0).unwrap_or(f64::NAN),
                percentile95_gap_percent: percentile(&gaps, 95.0).unwrap_or(f64::NAN),
                worst_gap_percent: gaps.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            }
        });
    RunStatistics {
        median_run: ranked[(ranked.len() - 1) / 2],
        worst_run: ranked[ranked.len() - 1],
        ranked_runs: ranked,
        finite_runs: finite.len(),
        best_cost,
        best_cost_hits,
        cost_summary: quartile_summary(&finite),
        runtime_summary: quartile_summary(&runtimes),
        total_runtime_seconds: runtimes.iter().sum(),
        distinct_assignments: (!finite.is_empty()).then_some(frequency.len()),
        most_frequent_assignment: most_frequent,
        exhaustive_gap,
    }
}

/// Repeat the GA family search of each component and summarize the runs (step 6).
///
/// The GA evolves a population of assignments over generations. For each new assignment it
/// checks every group for a common design and runs the cost search with the back-off. Random
/// choices make each run different, so repeated runs show how reproducible the search is; they
/// prove no global optimum. The commonality checks of the GA use the study constraint tolerance
/// and the family allowance; the checks of step 3 use the library tolerance and the commonality
/// allowance. The two searches can therefore judge one pattern differently.
/// `regions[product][k]` holds the region of each product for component `k`.
/// `exhaustive_costs` holds the cheapest finite cost of step 3 per component, or None.
///
/// Run `r` of component `c` draws from its own stream ([`metaheuristic_stream`]) and reads its own
/// clones of the regions, so the results do not depend on `options.workers`. With more than one
/// worker, the runs execute on scoped threads, and the line of a run prints when that run and every
/// earlier run have ended. A run time then includes the wait for a processor; compare run times
/// only within one worker count. With `options.share_metaheuristic_assignments`, the runs of one
/// component share their solved assignments (see that option).
///
/// # Errors
///
/// `InvalidInput` for shared assignments with more than one worker, or for a region that is not
/// native (box, convex hull, planar, or corner removal) with more than one worker, because the
/// provider of a dynamic region can hold callbacks that run only on their owner thread (the study
/// makes planar regions). The errors of the family searches.
pub fn metaheuristic_study(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    regions: &[Vec<Region>],
    exhaustive_costs: &[Option<f64>],
    options: &UavStudyOptions,
    progress: &mut dyn FnMut(&str),
) -> Result<Vec<ComponentMetaheuristic>> {
    let components = QuadrotorComponent::all();
    let runs_per_component = options.number_metaheuristic_runs;
    let units = components.len() * runs_per_component;
    let settings = UnitSettings::new(options);
    // The runs share only read-only inputs, and each has its own stream and region clones.
    let runs = if options.share_metaheuristic_assignments {
        // Sharing solved assignments runs the runs of one component in order, in one call.
        if !options.workers.is_serial() {
            return Err(DesignOptError::InvalidInput(
                "sharing GA assignments runs the step 6 runs in order, so it needs one worker"
                    .into(),
            ));
        }
        let mut runs = Vec::with_capacity(units);
        for component in components.iter() {
            let clones: Vec<Region> = regions
                .iter()
                .map(|product| product[component.output_column()].clone())
                .collect();
            runs.extend(shared_metaheuristic_runs(
                problem, catalogues, &clones, *component, &settings, progress,
            )?);
        }
        runs
    } else if options.workers.is_serial() {
        // The serial loop on the calling thread clones the regions of any kind for each run.
        let mut runs = Vec::with_capacity(units);
        for unit in 0..units {
            let component = components[unit / runs_per_component];
            let clones: Vec<Region> = regions
                .iter()
                .map(|product| product[component.output_column()].clone())
                .collect();
            runs.push(metaheuristic_run(
                problem, catalogues, &clones, component, unit, &settings, progress,
            )?);
        }
        runs
    } else {
        // A dynamic region can hold owner-thread callbacks, so the threads clone native copies only.
        let copies = NativeCopies::new(regions)?;
        map_with_progress(
            options.workers,
            units,
            |unit, progress| {
                let component = components[unit / runs_per_component];
                metaheuristic_run(
                    problem,
                    catalogues,
                    &copies.component(component.output_column()),
                    component,
                    unit,
                    &settings,
                    progress,
                )
            },
            progress,
        )?
    };
    let mut runs = runs.into_iter();
    let mut study = Vec::new();
    for component in components {
        let runs: Vec<MetaheuristicRun> = runs.by_ref().take(runs_per_component).collect();
        let statistics = run_statistics(
            &runs,
            exhaustive_costs
                .get(component.output_column())
                .copied()
                .flatten(),
        );
        study.push(ComponentMetaheuristic {
            best_run: statistics.ranked_runs[0],
            runs,
            statistics,
        });
    }
    Ok(study)
}

/// Run one GA family search of one component (one unit of step 6).
///
/// `regions` holds the region of `component` of every product. `unit` is the position of the run
/// in the step (component order, then run order). Its run number within the component selects the
/// random stream and gives the run number of the progress line.
fn metaheuristic_run(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    regions: &[Region],
    component: QuadrotorComponent,
    unit: usize,
    options: &UnitSettings,
    progress: &mut dyn FnMut(&str),
) -> Result<MetaheuristicRun> {
    progress(&format!(
        "  metaheuristic {component:?}, run {} of {}",
        unit % options.number_metaheuristic_runs + 1,
        options.number_metaheuristic_runs
    ));
    let started = Instant::now();
    let hull = catalogues.hull(component);
    let domain = project_box(&problem.design_space, &component_columns(component))?;
    let references: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let family_options = metaheuristic_family_options(options, hull, &domain);
    let mut constraint = |design: ArrayView1<'_, f64>| hull_deficit(hull, design);
    let mut cost_search = AssignmentCostSearch::new(options.constraint_backoff);
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Components {
            regions: &references,
        },
        None,
        &family_options,
        &mut metaheuristic_stream(
            options.random_seed,
            component.output_column(),
            unit % options.number_metaheuristic_runs,
        ),
        |design, assignment| assignment_cost(problem, component, design, assignment),
        Some(&mut constraint),
        None,
        &mut FamilyExecution {
            optimizer: Some(&mut cost_search),
            ..Default::default()
        },
    )?;
    Ok(metaheuristic_record(
        result,
        started.elapsed().as_secs_f64(),
    ))
}

/// Run every GA run of one component in one call that shares the solved assignments (step 6 with sharing).
///
/// `regions` holds the region of `component` of every product. Run `k` draws from
/// `metaheuristic_stream(random_seed, component.output_column(), k)`, as in the independent path,
/// and its progress line prints when it starts. The run time of a run is the search time of its
/// family result (`diagnostics.elapsed_seconds`).
fn shared_metaheuristic_runs(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    regions: &[Region],
    component: QuadrotorComponent,
    options: &UnitSettings,
    progress: &mut dyn FnMut(&str),
) -> Result<Vec<MetaheuristicRun>> {
    let runs = options.number_metaheuristic_runs;
    let hull = catalogues.hull(component);
    let domain = project_box(&problem.design_space, &component_columns(component))?;
    let references: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let family_options = metaheuristic_family_options(options, hull, &domain);
    let mut constraint = |design: ArrayView1<'_, f64>| hull_deficit(hull, design);
    let mut cost_search = AssignmentCostSearch::new(options.constraint_backoff);
    let mut generators: Vec<ChaCha8Rng> = (0..runs)
        .map(|run| metaheuristic_stream(options.random_seed, component.output_column(), run))
        .collect();
    let mut run_started = |run: usize| {
        progress(&format!(
            "  metaheuristic {component:?}, run {} of {runs} (shared assignments)",
            run + 1
        ));
    };
    let results = optimize_product_family_runs(
        FamilyGeometry::Components {
            regions: &references,
        },
        &family_options,
        &mut generators,
        |design, assignment| assignment_cost(problem, component, design, assignment),
        Some(&mut constraint),
        None,
        &mut FamilyExecution {
            optimizer: Some(&mut cost_search),
            ..Default::default()
        },
        Some(&mut run_started),
    )?;
    Ok(results
        .into_iter()
        .map(|result| {
            let elapsed = result.diagnostics.elapsed_seconds;
            metaheuristic_record(result, elapsed)
        })
        .collect())
}

/// Return the GA family settings of step 6: the population, generations, and one elite of the study,
/// the family allowance for the cost and commonality searches, the hull facet rows, and the study tolerance.
fn metaheuristic_family_options(
    options: &UnitSettings,
    hull: &CatalogueHull,
    domain: &DesignBox,
) -> FamilyOptimizationOptions {
    FamilyOptimizationOptions {
        assignment_search: FamilyAssignmentSearch::Genetic(AssignmentGeneticOptions {
            population_size: options.metaheuristic_population_size,
            generations: options.metaheuristic_generations,
            elite_count: usize::from(options.metaheuristic_population_size > 1),
            ..Default::default()
        }),
        continuous: ContinuousSearchOptions {
            maximum_evaluations: options.family_maximum_evaluations,
            ..FamilyOptimizationOptions::default().continuous
        },
        common_design: commonality_options(
            hull_rows(hull, domain),
            options.family_maximum_evaluations,
            options.constraint_tolerance,
        ),
        feasibility_tolerance: options.constraint_tolerance,
        retain_candidates: options.retain_history,
        ..Default::default()
    }
}

/// Summarize one GA family result as a step 6 run with the given run time, in seconds.
/// The best run assignment is the cheapest feasible candidate with a finite verified cost.
fn metaheuristic_record(
    result: FamilyOptimizationResult,
    elapsed_seconds: f64,
) -> MetaheuristicRun {
    let best = result
        .best
        .as_ref()
        .filter(|candidate| candidate.cost.is_some_and(f64::is_finite));
    MetaheuristicRun {
        assignment: best.map(|candidate| candidate.assignment.clone()),
        design: best.and_then(|candidate| candidate.design.clone()),
        cost: best.and_then(|candidate| candidate.cost),
        finite_cost_assignments: result
            .assignment_results
            .iter()
            .filter(|entry| {
                entry.status == SearchOutcome::Feasible && entry.cost.is_some_and(f64::is_finite)
            })
            .count(),
        elapsed_seconds,
        result,
    }
}

// ---------------------------------------------------------------------------------------------
// Step 7: independent designs
// ---------------------------------------------------------------------------------------------

/// Return the full design of each product in one family: for each component, the chosen
/// assignment gives the group of the product, and the design of that group fills the component
/// coordinates. `choices` holds one `(assignment, packed design)` per component in component
/// order. Return None when one component has no choice: the family then gives no full design.
pub fn family_member_designs(
    choices: &[Option<(AssignmentScheme, Array1<f64>)>],
    products: usize,
) -> Option<Vec<Array1<f64>>> {
    let mut designs = vec![Array1::zeros(13); products];
    for (component, choice) in QuadrotorComponent::all().iter().zip(choices) {
        let (assignment, packed) = choice.as_ref()?;
        let width = component.dimension();
        for (product, design) in designs.iter_mut().enumerate() {
            let group = assignment.groups()[product];
            for (local, column) in component_columns(*component).into_iter().enumerate() {
                design[column] = packed[group * width + local];
            }
        }
    }
    Some(designs)
}

/// Status of one start of step 7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartStatus {
    /// The start is valid, and a search ran from it.
    Searched,
    /// The start is not valid, or its cost is not finite. No search ran.
    Invalid,
    /// The start equals the earlier start with this index. No search ran.
    Duplicate(usize),
    /// The family gives no design for this product.
    Unavailable,
}

/// Evidence of one start of one product in step 7.
#[derive(Debug, Clone)]
pub struct IndependentStart {
    /// Start name: seed, stored, box, box-unshared, component, component-unshared, or metaheuristic.
    pub name: String,
    /// Start design, or None when unavailable.
    pub design: Option<Array1<f64>>,
    /// What happened with this start.
    pub status: StartStatus,
    /// Raw constraint values of the start: requirement deficits, then hull deficits.
    pub start_residual: Option<Array1<f64>>,
    /// Total production cost of a valid start.
    pub start_cost: Option<f64>,
    /// Kept design of the search: the solver result when it is valid and no more expensive, else the start.
    pub result: Option<Array1<f64>>,
    /// Cost of the kept design.
    pub cost: Option<f64>,
    /// Whether the solver result is a valid design inside the bounds.
    pub candidate_valid: Option<bool>,
    /// Whether the solver result replaced the start.
    pub candidate_accepted: bool,
    /// Complete pattern-search result of a searched start.
    pub search: Option<ConstrainedPatternSearchResult>,
    /// Wall-clock time of the search, in seconds.
    pub elapsed_seconds: f64,
}

/// Independent designs of step 7.
#[derive(Debug, Clone)]
pub struct IndependentDesigns {
    /// Kept design of each product, one per row.
    pub designs: Array2<f64>,
    /// Total production cost of each kept design.
    pub total_cost: Array1<f64>,
    /// Index of the start that gave each kept design.
    pub kept_start: Vec<usize>,
    /// Evidence of every start of every product, `starts[product][start]`.
    pub starts: Vec<Vec<IndependentStart>>,
    /// Cost of each component over all products, plus one complexity cost per product.
    pub component_total_cost: [f64; 5],
    /// Wall-clock time of the step, in seconds.
    pub elapsed_seconds: f64,
}

/// Return the total cost, the raw constraint values, and the fleet component costs of one design.
///
/// Constraint values are `limit - response` for each finite lower limit, `response - limit` for
/// each finite upper limit, then the five hull deficits. A nonpositive value meets its requirement.
/// `model` holds the physical configuration of `fleet`. It returns the results of
/// `drone_individual_design_model` and reuses the hull scores of the blocks that a poll step
/// keeps. The constraint values are raw, not normalized by the limits.
fn independent_response(
    problem: &UavProblem,
    variant: usize,
    fleet: &FleetConfig,
    model: &RefCell<QuadrotorModel<'_>>,
    design: ArrayView1<'_, f64>,
) -> Result<(f64, Vec<f64>, [f64; 5])> {
    let response = model
        .borrow_mut()
        .evaluate_fleet(design.insert_axis(Axis(0)), fleet)?;
    let performance = response.performance().row(0);
    let mut component_costs = [0.0; 5];
    for (component, cost) in component_costs.iter_mut().enumerate() {
        *cost = performance[component];
    }
    let mut constraints = Vec::new();
    for (column, limit) in problem.performance_lower.row(variant).iter().enumerate() {
        if limit.is_finite() {
            constraints.push(limit - performance[5 + column]);
        }
    }
    for (column, limit) in problem.performance_upper.row(variant).iter().enumerate() {
        if limit.is_finite() {
            constraints.push(performance[5 + column] - limit);
        }
    }
    constraints.extend(response.physical_feasibility().row(0).iter().copied());
    Ok((component_costs.iter().sum(), constraints, component_costs))
}

/// Last evaluated design of one independent search: the design, its cost, and its constraint values.
/// Pattern search asks for the objective and the constraints of one design in two calls.
type LastResponse = Option<(Array1<f64>, f64, Vec<f64>)>;

/// Find the cheapest independent design of each product from several valid starts (step 7).
///
/// `starts` holds `(name, designs)` pairs in search order; `designs[product]` is None when the
/// start is unavailable for that product. The first start must be the seed. For each product:
/// 1. Each start is skipped when it is unavailable, not valid, or equal to an earlier start.
/// 2. Constrained pattern search minimizes the total production cost from each other start,
///    subject to the requirements and the hulls. The search keeps its start unless its result
///    is valid and costs the same or less.
/// 3. The cheapest kept design of all searches wins. Equal costs keep the earlier start.
///
/// An independent design therefore never costs more than any valid start. Each search is local
/// and bounded.
///
/// The products share only read-only inputs, and the searches draw no random number, so the
/// results do not depend on `options.workers`. With more than one worker, the products run on
/// scoped threads, and the line of a product prints when that product and every earlier one have
/// ended. The component totals add the products in product order, as the serial loop does.
///
/// # Errors
///
/// `Evaluation` that names the product whose seed is not a valid design with a finite cost; the
/// errors of the model and the searches.
pub fn independent_designs(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    starts: &[(String, Vec<Option<Array1<f64>>>)],
    options: &UavStudyOptions,
    progress: &mut dyn FnMut(&str),
) -> Result<IndependentDesigns> {
    let started = Instant::now();
    let products = problem.variant_names.len();
    let settings = UnitSettings::new(options);
    // The products share only read-only inputs; each builds its own model.
    let results = map_with_progress(
        options.workers,
        products,
        |variant, progress| {
            independent_product(problem, catalogues, starts, &settings, variant, progress)
        },
        progress,
    )?;
    let mut designs = Array2::zeros((products, problem.design_space.dimension()));
    let mut total_cost = Array1::zeros(products);
    let mut kept_start = Vec::new();
    let mut all_starts = Vec::new();
    let mut component_total_cost = [0.0; 5];
    for (variant, result) in results.into_iter().enumerate() {
        for (component, value) in result.component_costs.iter().enumerate() {
            component_total_cost[component] += value;
        }
        designs.row_mut(variant).assign(&result.design);
        total_cost[variant] = result.cost;
        kept_start.push(result.kept_start);
        all_starts.push(result.starts);
    }
    for value in &mut component_total_cost {
        *value += problem.complexity_cost * products as f64;
    }
    Ok(IndependentDesigns {
        designs,
        total_cost,
        kept_start,
        starts: all_starts,
        component_total_cost,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Independent design of one product (one unit of step 7).
struct IndependentProduct {
    /// Kept design.
    design: Array1<f64>,
    /// Total production cost of the kept design.
    cost: f64,
    /// Cost of each component of the kept design.
    component_costs: [f64; 5],
    /// Index of the start that gave the kept design.
    kept_start: usize,
    /// Evidence of every start, in start order.
    starts: Vec<IndependentStart>,
}

/// Search the independent design of one product from every start (one unit of step 7).
/// Inputs, steps, and errors follow `independent_designs`; `progress` receives the product line.
fn independent_product(
    problem: &UavProblem,
    catalogues: &QuadrotorCatalogues,
    starts: &[(String, Vec<Option<Array1<f64>>>)],
    options: &UnitSettings,
    variant: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<IndependentProduct> {
    let product_name = &problem.variant_names[variant];
    let dimension = problem.design_space.dimension();
    let product_started = Instant::now();
    let fleet = FleetConfig::new(
        problem.payloads[variant],
        problem.number_units[variant],
        problem.economies_of_scale_factor,
    )?
    .with_battery_voltage(problem.battery_voltage())?;
    // One score-reusing model per product: a poll candidate changes one coordinate, so four
    // of the five component blocks repeat and keep their hull scores.
    let model = RefCell::new(QuadrotorModel::new(
        *fleet.system(),
        catalogues,
        QuadrotorOptions::default(),
    ));
    let response = |design: ArrayView1<'_, f64>| {
        independent_response(problem, variant, &fleet, &model, design)
    };
    let inside = |design: &Array1<f64>| {
        design.iter().enumerate().all(|(column, value)| {
            value.is_finite()
                && *value >= problem.design_space.lower()[column]
                && *value <= problem.design_space.upper()[column]
        })
    };
    let mut records: Vec<IndependentStart> = Vec::new();
    for (index, (name, start_designs)) in starts.iter().enumerate() {
        let mut record = IndependentStart {
            name: name.clone(),
            design: start_designs.get(variant).cloned().flatten(),
            status: StartStatus::Unavailable,
            start_residual: None,
            start_cost: None,
            result: None,
            cost: None,
            candidate_valid: None,
            candidate_accepted: false,
            search: None,
            elapsed_seconds: 0.0,
        };
        if let Some(design) = record.design.clone() {
            if let Some(earlier) = records
                .iter()
                .position(|other| other.design.as_ref() == Some(&design))
            {
                record.status = StartStatus::Duplicate(earlier);
            } else if !inside(&design) {
                record.status = StartStatus::Invalid;
            } else {
                let (start_cost, residual, _) = response(design.view())?;
                let valid = residual.iter().all(|value| *value <= 0.0) && start_cost.is_finite();
                record.start_residual = Some(Array1::from_vec(residual));
                if !valid {
                    record.status = StartStatus::Invalid;
                } else {
                    record.start_cost = Some(start_cost);
                    let search_started = Instant::now();
                    let width = record.start_residual.as_ref().map_or(0, Array1::len);
                    let last: RefCell<LastResponse> = RefCell::new(None);
                    let evaluate = |point: ArrayView1<'_, f64>| -> Result<(f64, Vec<f64>)> {
                        if let Some((design, cost, values)) = &*last.borrow()
                            && design.view() == point
                        {
                            return Ok((*cost, values.clone()));
                        }
                        let (cost, values, _) = response(point)?;
                        *last.borrow_mut() = Some((point.to_owned(), cost, values.clone()));
                        Ok((cost, values))
                    };
                    let mut objective = |point: ArrayView1<'_, f64>| Ok(evaluate(point)?.0);
                    let mut residuals = |point: ArrayView1<'_, f64>| {
                        ConstraintResiduals::new(
                            Array1::from_vec(evaluate(point)?.1),
                            Array1::zeros(0),
                        )
                    };
                    let mut constraints = NonlinearConstraints::new(
                        &mut residuals,
                        ConstraintTolerances::uniform(width, 0, options.constraint_tolerance)?,
                    )?;
                    let search = pattern_search_with_constraints(
                        &mut objective,
                        design.view(),
                        &problem.design_space,
                        &mut constraints,
                        &ConstrainedPatternSearchOptions {
                            skip_ruled_out_constraints: false,
                            search: PatternSearchOptions {
                                max_iterations: 100 * dimension,
                                max_evaluations: options.individual_maximum_evaluations,
                                retain_history: false,
                                ..Default::default()
                            },
                        },
                        None,
                    )?;
                    // Exact qualification of the solver result, independent of its status.
                    let candidate = search.point.clone();
                    let mut kept = (design.clone(), start_cost);
                    let mut candidate_valid = false;
                    if inside(&candidate) {
                        let (candidate_cost, values, _) = response(candidate.view())?;
                        candidate_valid =
                            values.iter().all(|value| *value <= 0.0) && candidate_cost.is_finite();
                        if candidate_valid && candidate_cost <= start_cost {
                            kept = (candidate, candidate_cost);
                            record.candidate_accepted = true;
                        }
                    }
                    record.candidate_valid = Some(candidate_valid);
                    record.result = Some(kept.0);
                    record.cost = Some(kept.1);
                    record.search = Some(search);
                    record.status = StartStatus::Searched;
                    record.elapsed_seconds = search_started.elapsed().as_secs_f64();
                }
            }
        }
        if index == 0 && record.status != StartStatus::Searched {
            return Err(DesignOptError::Evaluation(format!(
                "the seed of product {product_name} must be a valid design with a finite cost"
            )));
        }
        records.push(record);
    }
    // The seed was searched, so at least one cost exists. A strict comparison keeps the earlier start.
    let mut best = 0;
    for (index, record) in records.iter().enumerate().skip(1) {
        if record.status == StartStatus::Searched
            && record.cost.unwrap_or(f64::INFINITY) < records[best].cost.unwrap_or(f64::INFINITY)
        {
            best = index;
        }
    }
    let kept = records[best]
        .result
        .clone()
        .expect("a searched start keeps a design");
    let (cost, _, component_costs) = response(kept.view())?;
    progress(&format!(
        "  independent design of {product_name}: {} of {} starts searched; kept the {} start, cost {:.10e} (seed alone: {:.10e}); {:.1} s",
        records
            .iter()
            .filter(|record| record.status == StartStatus::Searched)
            .count(),
        records.len(),
        records[best].name,
        cost,
        records[0].cost.unwrap_or(f64::NAN),
        product_started.elapsed().as_secs_f64()
    ));
    Ok(IndependentProduct {
        design: kept,
        cost,
        component_costs,
        kept_start: best,
        starts: records,
    })
}

// ---------------------------------------------------------------------------------------------
// Cost summary
// ---------------------------------------------------------------------------------------------

/// Family cost of one search against the independent designs.
#[derive(Debug, Clone)]
pub struct SearchCost {
    /// Search name, such as box, component, or metaheuristic.
    pub name: String,
    /// Cheapest finite assignment cost of each component, or None.
    pub component_minimum: Vec<Option<f64>>,
    /// Sum of the component minima, or None when one is unavailable.
    pub total: Option<f64>,
    /// `(total - individual total) / individual total * 100`. A negative value is a saving.
    /// None when a total is unavailable or the individual total is zero.
    pub relative_difference_percent: Option<f64>,
}

/// Comparison of every family search with the independent designs.
#[derive(Debug, Clone)]
pub struct CostSummary {
    /// Total of the independent component costs, or None when one is not finite.
    pub individual_total: Option<f64>,
    /// One comparison per family search.
    pub searches: Vec<SearchCost>,
}

/// Compare the cheapest family of each search with the independent designs.
///
/// A missing component cost is never replaced by a number: a number would claim a cost that no
/// search found. The family total and its difference then stay unavailable.
pub fn cost_summary(
    individual_component_totals: &[f64],
    searches: &[(String, Vec<Option<f64>>)],
) -> CostSummary {
    let individual_total = individual_component_totals
        .iter()
        .all(|value| value.is_finite())
        .then(|| individual_component_totals.iter().sum::<f64>());
    CostSummary {
        individual_total,
        searches: searches
            .iter()
            .map(|(name, minima)| {
                let total = (!minima.is_empty()
                    && minima.iter().all(|value| value.is_some_and(f64::is_finite)))
                .then(|| minima.iter().flatten().sum::<f64>());
                let relative_difference_percent = match (total, individual_total) {
                    (Some(total), Some(individual)) if individual != 0.0 => {
                        Some((total - individual) / individual * 100.0)
                    }
                    _ => None,
                };
                SearchCost {
                    name: name.clone(),
                    component_minimum: minima.clone(),
                    total,
                    relative_difference_percent,
                }
            })
            .collect(),
    }
}
