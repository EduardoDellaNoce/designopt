//! Gaussian-process Bayesian optimization of expensive bounded objectives with actual constraint
//! evidence.
//!
//! Behavior: the solver evaluates initial designs, fits a Gaussian process (GP) to the
//! observations, and then repeats: optimize an acquisition from several starts, evaluate the best
//! new candidates, and refit. [`bayesian_optimization_with_callbacks`] lists the exact steps, the
//! stop rules, and the budget signals.
//!
//! Theory: the GP gives a predicted mean and a latent standard deviation at every design. The
//! acquisition (expected improvement by default) trades a low predicted mean against high
//! uncertainty, so each expensive evaluation goes where improvement is likely or the model knows
//! little. Constraints enter the search in one of three ways: direct queries (one budget row
//! each), surrogate means (`use_surrogate_constraints`), or the probability of feasibility of
//! `FeasibilityModel` (`modeled_feasibility`). In every mode the actual residuals of each evaluated
//! design decide feasibility; a model never does. Limits: the GP assumes a smooth objective and
//! costs cubic work in the training rows. A threshold stop is the only success, and no result
//! certifies a global optimum. Native seeds do not reproduce NumPy samples.
//!
//! ```rust
//! use designopt_core::{DesignBox, Result};
//! use designopt_point::bayesian::{BayesianOptions, bayesian_optimization};
//! use designopt_point::population::PopulationProblem;
//! use ndarray::{ArrayView1, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let bounds = DesignBox::new(array![-2.0], array![2.0])?;
//! let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
//! let mut problem = PopulationProblem::new(&mut objective, &bounds);
//! let options = BayesianOptions {
//!     initial_evaluations: 3,
//!     max_iterations: 2,
//!     trial_batch_size: 4,
//!     ..BayesianOptions::default()
//! };
//! let mut rng = ChaCha8Rng::seed_from_u64(7);
//! // `None`: the solver samples all three initial rows.
//! let result = bayesian_optimization(&mut problem, None, &mut rng, &options)?;
//! assert_eq!(result.counts.objective, result.evaluated_points.nrows());
//! assert!(result.objective_value <= result.initial_objective_value);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod acquisition;
mod gaussian_process;

pub use acquisition::{
    AcquisitionOptimizerOutput, AcquisitionProblem, FeasibilityModel, expected_improvement,
    probability_of_improvement,
};
pub use gaussian_process::{
    GaussianBasis, GaussianKernel, GaussianProcess, GaussianProcessFitOptions,
    GaussianProcessPrediction, GaussianProcessSettings, SurrogateModel, UncertaintyKind,
};

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::rc::Rc;
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice, concatenate};
use rand::{Rng, RngCore};
use rand_chacha::ChaCha8Rng;

use crate::accounting::{EvaluationBudget, EvaluationLedger, EvaluationReservation};
use crate::constrained::{ConstraintResiduals, ConstraintTolerances, NonfiniteModelPolicy};
use crate::evaluation::objective_channel;
use crate::population::PopulationProblem;
use crate::{EvaluationCounts, OptimizationStatus};

/// Name the purpose of a sampler call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplingPhase {
    /// The rows that fill the initial design up to `initial_evaluations`.
    Initial,
    /// The starts of the acquisition searches of one iteration.
    Trial,
}

impl SamplingPhase {
    /// Return the exact interface name: `initial` or `trial`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::Trial => "trial",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Initial, Self::Trial];

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|phase| designopt_core::choice_names::choice_name_matches(name, phase.as_str()))
    }
}
designopt_core::assert_choice_names!(SamplingPhase);

/// Name the score that the acquisition search of one iteration optimized.
///
/// The values are the DesignOptPy values of `BayesianIteration.acquisition_kind`. A run without
/// modeled feasibility records `Acquisition` in every iteration.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BayesianAcquisitionKind {
    /// The plain acquisition of the objective model (`"acquisition"`). This is the default.
    #[default]
    Acquisition,
    /// The acquisition times the probability of feasibility, with a feasible observation
    /// (`"feasibility_weighted"`): the expected feasible improvement for expected improvement.
    FeasibilityWeighted,
    /// The probability of feasibility alone, before a feasible observation exists (`"feasibility"`).
    Feasibility,
}

impl BayesianAcquisitionKind {
    /// Return the exact interface name: `acquisition`, `feasibility_weighted`, or `feasibility`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Acquisition => "acquisition",
            Self::FeasibilityWeighted => "feasibility_weighted",
            Self::Feasibility => "feasibility",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [
        Self::Acquisition,
        Self::FeasibilityWeighted,
        Self::Feasibility,
    ];

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| designopt_core::choice_names::choice_name_matches(name, kind.as_str()))
    }
}
designopt_core::assert_choice_names!(BayesianAcquisitionKind);

/// Return `count` finite design rows inside the box for the given phase.
///
/// The sampler receives the box, the row count (never zero), the caller's generator, and the
/// phase. The solver checks the shape, the finiteness, and the box membership of the rows.
pub type BayesianSampler<'a> =
    dyn FnMut(&DesignBox, usize, &mut dyn RngCore, SamplingPhase) -> Result<Array2<f64>> + 'a;

/// Return one finite nonnegative acquisition score per design row; larger scores are preferred.
///
/// The inputs are the design rows, a shared handle to the model fitted before this acquisition,
/// the incumbent objective (`current_best`), and the exploration offset. The handle is the model
/// that the solver holds and records (`BayesianIteration::previous_surrogate`). A callback that
/// only scores calls `model.predict` or passes `model.as_ref()` to a function that takes
/// `&dyn SurrogateModel`. A callback that must keep the model after the call clones the handle
/// (`Rc::clone(model)`), which shares the model without a copy; an interface binding uses this to
/// give the model to a host language. Rust names this type `AcquisitionCallback` because
/// `AcquisitionFunction` is the choice of built-in or custom.
pub type AcquisitionCallback<'a> =
    dyn FnMut(ArrayView2<'_, f64>, &Rc<dyn SurrogateModel>, f64, f64) -> Result<Array1<f64>> + 'a;

/// Minimize the negative acquisition of one `AcquisitionProblem` and return its output record.
pub type AcquisitionOptimizer<'a> =
    dyn FnMut(&mut AcquisitionProblem<'_>) -> Result<AcquisitionOptimizerOutput> + 'a;

/// Return the next finite nonnegative exploration offset from the initial offset, the current
/// offset, and the one-based iteration. The solver calls it from iteration 2. Return `current`
/// for a constant schedule.
pub type ExplorationUpdate<'a> = dyn FnMut(f64, f64, usize) -> Result<f64> + 'a;

/// Fit a model to the training window of one response and return a shared handle to it.
///
/// Inputs: the design rows of the window `(n_samples, n_variables)`, one response value per row,
/// the run options, and the fit context (`BayesianFitContext`: the response of the fit and, with
/// `warm_start_hyperparameters`, the model that the trainer returned at the previous fit of that
/// response). The window holds the newest `max_training_samples` observations (all by default).
/// The solver calls the trainer for the objective and, in surrogate mode and with modeled
/// feasibility, for each fitted constraint column. Each call is one model fit of `max_model_fits`.
/// A trainer that returns `fit_bayesian_model(points, values, options, context.previous.map(|model|
/// model.as_ref()))` reproduces the built-in fit exactly, with and without warm starts.
pub type ModelTrainer<'a> = dyn FnMut(
        ArrayView2<'_, f64>,
        ArrayView1<'_, f64>,
        &BayesianOptions,
        &BayesianFitContext<'_>,
    ) -> Result<Rc<dyn SurrogateModel>>
    + 'a;

/// Name the response of one model fit: the objective, or one constraint column.
///
/// The solver fits one model per response. The objective is one response. With
/// `use_surrogate_constraints`, each inequality and each equality column of the constraint
/// residuals is one response too; with `modeled_feasibility`, each inequality column is one. A
/// `ModelTrainer` receives the response in its `BayesianFitContext`, so it can tell the objective
/// from a constraint column. The value is `Copy`, `Eq`, and `Hash`, so it can be a map key: a
/// trainer can keep its own state per response, or choose another model family for one response.
/// DesignOptPy has the same record name, kind names, and zero-based column
/// (`BayesianResponse(kind, column)`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BayesianResponse {
    /// The objective (kind `objective`, no column).
    Objective,
    /// Zero-based column `j` of `ConstraintResiduals::inequality` (kind `inequality`).
    Inequality(usize),
    /// Zero-based column `j` of `ConstraintResiduals::equality` (kind `equality`).
    Equality(usize),
}

impl BayesianResponse {
    /// Return the exact kind name: `objective`, `inequality`, or `equality`.
    pub const fn kind_str(self) -> &'static str {
        match self {
            Self::Objective => "objective",
            Self::Inequality(_) => "inequality",
            Self::Equality(_) => "equality",
        }
    }

    /// Return the zero-based constraint column, or `None` for the objective.
    pub const fn column(self) -> Option<usize> {
        match self {
            Self::Objective => None,
            Self::Inequality(column) | Self::Equality(column) => Some(column),
        }
    }
}

/// State of one model fit that the solver passes to a `ModelTrainer`.
///
/// The solver builds one context per trainer call. `response` names what the call fits.
/// `previous` is the model that the trainer returned at the previous fit of the same response in
/// the same run, when `BayesianOptions::warm_start_hyperparameters` is true. It is `None` at the
/// first fit of each response, and always `None` when the option is false. The trainer decides
/// what to do with it; `fit_bayesian_model` uses it as the start of the likelihood search, as the
/// built-in fit does. The handle is the one that the solver keeps, so it points to the model that
/// the trainer returned (`Rc::ptr_eq` holds); `Rc::clone` keeps the model after the call.
/// DesignOptPy has the same record name and fields (`BayesianFitContext(response, previous)`).
#[derive(Clone, Copy)]
pub struct BayesianFitContext<'m> {
    /// Response of this fit.
    pub response: BayesianResponse,
    /// Model of the previous fit of `response`, or `None`.
    pub previous: Option<&'m Rc<dyn SurrogateModel>>,
}

/// Observe each completed iteration record and return true to stop the run with `Stopped`.
pub type BayesianStopCallback<'a> = dyn FnMut(&BayesianIteration) -> bool + 'a;

/// Return the residuals of one design for an acquisition search (the type of
/// `AcquisitionProblem::constraints`).
type ResidualQuery<'a> = dyn FnMut(ArrayView1<'_, f64>) -> Result<ConstraintResiduals> + 'a;

/// Choose the acquisition that scores candidate designs.
#[derive(Default)]
pub enum AcquisitionFunction<'a> {
    /// `expected_improvement`, with latent uncertainty. This is the default.
    #[default]
    ExpectedImprovement,
    /// `probability_of_improvement`, with latent uncertainty.
    ProbabilityOfImprovement,
    /// A caller-supplied acquisition. Its uncertainty kind is not declared, so the records report
    /// `acquisition_uncertainty_kind: None`.
    Custom(&'a mut AcquisitionCallback<'a>),
}

/// Bundle the optional collaborators of `bayesian_optimization_with_callbacks`.
///
/// A missing collaborator uses the native default: uniform box sampling (`sample_box`),
/// expected improvement, the native SQP acquisition search, halving of the exploration offset,
/// `fit_bayesian_model`, and no stop request.
#[derive(Default)]
pub struct BayesianCallbacks<'a> {
    /// Generates the missing initial rows and the trial starts of each iteration.
    pub sampling_function: Option<&'a mut BayesianSampler<'a>>,
    /// Scores candidate designs.
    pub acquisition_function: AcquisitionFunction<'a>,
    /// Minimizes the negative acquisition from one trial start.
    pub acquisition_optimizer: Option<&'a mut AcquisitionOptimizer<'a>>,
    /// Updates the exploration offset from iteration 2.
    pub exploration_update: Option<&'a mut ExplorationUpdate<'a>>,
    /// Fits the objective model and the constraint models, one call per response fit.
    pub model_trainer: Option<&'a mut ModelTrainer<'a>>,
    /// Observes each completed iteration and can request a stop.
    pub stop_callback: Option<&'a mut BayesianStopCallback<'a>>,
}

/// Configure Bayesian sampling, acquisition, the Gaussian-process fit, budgets, and retention.
///
/// The defaults equal those of DesignOptPy `BayesianOptions`: ten initial rows, 30 acquisition
/// iterations, 100 trial starts, one newly evaluated candidate per iteration, and the initial
/// exploration offset 0.2. The Gaussian process works on standardized data, so
/// `kernel_length_scale`, `signal_variance`, and `noise` are in standardized units.
#[derive(Clone, Debug)]
pub struct BayesianOptions {
    /// Maximum acquisition iterations. Zero evaluates only the initial observations.
    pub max_iterations: usize,
    /// Positive target initial observation count, including supplied designs. Exact
    /// deduplication can reduce the evaluated count.
    pub initial_evaluations: usize,
    /// Positive number of trial starts (one acquisition search each) per iteration.
    pub trial_batch_size: usize,
    /// Positive number of top-ranked new candidates evaluated per iteration, at most
    /// `trial_batch_size`.
    pub evaluate_from_batch: usize,
    /// Finite nonnegative offset subtracted from the built-in improvement target in iteration 1.
    /// A custom acquisition can interpret it differently.
    pub initial_exploration: f64,
    /// Objective value at or below which a feasible incumbent stops the run. Any value except
    /// NaN; negative infinity (the default) disables the early stop.
    pub objective_threshold: f64,
    /// Finite nonnegative feasibility tolerance for every residual column, or `None` (default)
    /// for the tolerances of the problem's constraints (`DEFAULT_CONSTRAINT_TOLERANCE` when they
    /// were omitted).
    pub constraint_tolerance: Option<f64>,
    /// False (default) removes exact duplicate initial rows and excludes known candidates. True
    /// allows repeated evaluations, for example of a noisy objective.
    pub allow_repeated_evaluations: bool,
    /// False (default): the acquisition search evaluates the actual constraints, one budget row
    /// per query. True: one model per residual column; the search uses the predicted means and no
    /// budget row. Actual residuals decide feasibility in both modes.
    pub use_surrogate_constraints: bool,
    /// Kernel family of every built-in model (objective and surrogate constraints).
    pub kernel: GaussianKernel,
    /// Mean basis of every built-in model.
    pub basis: GaussianBasis,
    /// Finite positive starting (or fixed) rational-quadratic shape, or `None` to start at 1.
    /// Only valid with `GaussianKernel::RationalQuadratic`; the fit then also chooses the shape.
    pub rational_quadratic_alpha: Option<f64>,
    /// Finite positive starting (or fixed) length scale, or `None` for the data-based start.
    pub kernel_length_scale: Option<f64>,
    /// Finite positive starting (or fixed) signal variance, or `None` for the data-based start.
    pub signal_variance: Option<f64>,
    /// Finite nonnegative starting (or fixed) noise variance, or `None` for the data-based start.
    pub noise: Option<f64>,
    /// Fit the covariance settings by maximum marginal likelihood after each batch (default true).
    pub fit_hyperparameters: bool,
    /// Finite nonnegative lower bound of the fitted noise standard deviation in response units,
    /// or `None` for `max(1e-3, 0.01 * std(y))`.
    pub noise_standard_deviation_lower_bound: Option<f64>,
    /// Positive iteration limit of each likelihood search.
    pub hyperparameter_max_iterations: usize,
    /// Positive iteration limit of each default acquisition search.
    pub acquisition_max_iterations: usize,
    /// Positive number of newest observations used by each model fit, or `None` for all.
    /// Incumbent selection and repeat exclusion always use all observations. A finite window
    /// lowers the cubic fitting cost but can change acquisition choices and solution quality.
    pub max_training_samples: Option<usize>,
    /// True evaluates the selected design once more after the loop and returns that fresh
    /// observation. Default false reuses the selected observation.
    pub reevaluate_final_candidate: bool,
    /// Keep the fitted models in the records and the result (default true). False keeps none and
    /// skips every fit that no later acquisition needs.
    pub retain_surrogates: bool,
    /// Keep the trial starts, the candidates, and the optimizer outputs of each record (default
    /// true). The acquisition scores stay in both cases.
    pub retain_trial_points: bool,
    /// Positive record spacing: keep the first, every `history_stride`-th, and the latest record.
    pub history_stride: usize,
    /// Optional cap on the newest retained records; `Some(0)` keeps no record. Counts and stop
    /// callbacks stay complete.
    pub history_limit: Option<usize>,
    /// Maximum total objective and constraint callback rows recorded in the run ledger, including
    /// the initial batch, direct acquisition queries, and the fresh final observation. `None`
    /// (default) is unlimited. It applies together with the capacity of `evaluation_ledger`.
    pub max_evaluations: Option<usize>,
    /// Optional clone-shared row ledger of an enclosing run. `None` (default) starts an unlimited
    /// ledger for this run. With a shared ledger, `max_evaluations` and the result `counts` refer
    /// to the total rows of that ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Default false. True fits one model per inequality column at the start of each iteration,
    /// with the objective-model policy (window, family, warm start), and searches the acquisition
    /// without constraints and without constraint queries. The search score is
    /// `acquisition * PF` with a feasible observation and `PF` alone without one, where `PF` is the
    /// probability of feasibility of `FeasibilityModel`. The column tolerances are the run
    /// tolerances: `constraint_tolerance` when set, else those of the problem's constraints. It
    /// needs a problem with inequality constraints only and excludes `use_surrogate_constraints`.
    /// The probability guides the search; actual residuals still decide the incumbent.
    ///
    /// Theory: the product of the expected improvement and the probability is the expected
    /// feasible improvement (Schonlau, Welch, and Jones 1998; Gardner et al. 2014 call it
    /// constrained expected improvement). It rewards designs that are likely feasible and likely
    /// better, and it needs no feasible region in the search and no constraint query. Limit: the
    /// columns are assumed conditionally independent.
    pub modeled_feasibility: bool,
    /// Positive maximum number of model fits of the run, or `None` (default) for no limit. One fit
    /// is one call of the built-in fit or of `model_trainer` for one response column (the objective
    /// or one constraint column). The initial fit is always allowed. An iteration starts only when
    /// its fits fit the budget: one objective fit when the model is stale and one fit per
    /// constraint model; otherwise the run stops before it with `MaxModelFits`. A denied refit is
    /// the condition that the budget has no fit left for the refit after the last batch. The record
    /// of that iteration then keeps `surrogate: None` and `training_sample_count: None`, the result
    /// keeps `surrogate: None` (no model describes all observations), and the earlier records keep
    /// their models. The loop stops after that record with `MaxModelFits`, or with `Stopped` when
    /// the stop callback requests a stop at that record (the stop check runs first). A fresh final
    /// observation can still change the status, so the status does not identify a denied refit.
    pub max_model_fits: Option<usize>,
    /// Positive maximum number of acquisition rows of the run, or `None` (default) for no limit. One
    /// row is one design at which the solver evaluates its search score: a call of the negative
    /// acquisition given to the acquisition optimizer, or the scoring of one candidate; with modeled
    /// feasibility the probability at the same design belongs to the same row. An iteration does not
    /// start without a remaining row. A request beyond the remaining rows is denied before
    /// evaluation: the iteration keeps no record, does not count, and the run stops with
    /// `MaxAcquisitionRows`; its fits stay counted. Tradeoff: the default search does not know its
    /// request count in advance, so the budget stops a search instead of shortening it, and the
    /// work of the last iteration is lost.
    pub max_acquisition_rows: Option<usize>,
    /// Default false. True starts each built-in refit of a response (the objective or one
    /// constraint column) at the fitted `length_scale`, `signal_variance`, `noise`, and, for the
    /// rational-quadratic kernel, `rational_quadratic_alpha` of the previous fit of the same
    /// response. The configured start values apply to the first fit of each response only. It
    /// requires `fit_hyperparameters`. With a `model_trainer`, the solver passes the model that the
    /// trainer returned at the previous fit of the same response in `BayesianFitContext::previous`,
    /// and the trainer decides how to use it; `fit_bayesian_model` uses it as the built-in fit
    /// does. The solver keeps the last model of each response until its next fit. Theory and
    /// tradeoff: the previous values belong to the standardized coordinates of the previous data,
    /// and the refit standardizes with the current rows, so the start is near, not at, the previous
    /// optimum. The likelihood search usually needs fewer evaluations, but it can stay near the
    /// previous optimum, so models, selected designs, and work counts can change.
    pub warm_start_hyperparameters: bool,
}

impl Default for BayesianOptions {
    /// Use the DesignOptPy defaults, no row limit, and a ledger of this run: 30 iterations,
    /// 10 initial evaluations, 100 trial starts, 1 evaluated candidate per iteration, and exploration 0.2.
    fn default() -> Self {
        Self {
            max_iterations: 30,
            initial_evaluations: 10,
            trial_batch_size: 100,
            evaluate_from_batch: 1,
            initial_exploration: 0.2,
            objective_threshold: f64::NEG_INFINITY,
            constraint_tolerance: None,
            allow_repeated_evaluations: false,
            use_surrogate_constraints: false,
            kernel: GaussianKernel::default(),
            basis: GaussianBasis::default(),
            rational_quadratic_alpha: None,
            kernel_length_scale: None,
            signal_variance: None,
            noise: None,
            fit_hyperparameters: true,
            noise_standard_deviation_lower_bound: None,
            hyperparameter_max_iterations: 100,
            acquisition_max_iterations: 100,
            max_training_samples: None,
            reevaluate_final_candidate: false,
            retain_surrogates: true,
            retain_trial_points: true,
            history_stride: 1,
            history_limit: None,
            max_evaluations: None,
            evaluation_ledger: None,
            modeled_feasibility: false,
            max_model_fits: None,
            max_acquisition_rows: None,
            warm_start_hyperparameters: false,
        }
    }
}

impl BayesianOptions {
    /// Check every control before any callback or random draw.
    ///
    /// Errors (`InvalidInput`): a zero `initial_evaluations`, `trial_batch_size`,
    /// `evaluate_from_batch`, `history_stride`, `hyperparameter_max_iterations`, or
    /// `acquisition_max_iterations`; `evaluate_from_batch > trial_batch_size`;
    /// `max_training_samples == Some(0)`; a negative or nonfinite `initial_exploration`,
    /// `constraint_tolerance`, `noise`, or `noise_standard_deviation_lower_bound`; a nonpositive
    /// or nonfinite `kernel_length_scale`, `signal_variance`, or `rational_quadratic_alpha`;
    /// `rational_quadratic_alpha` with another kernel; a NaN `objective_threshold`;
    /// `max_model_fits` or `max_acquisition_rows` equal to `Some(0)`;
    /// `warm_start_hyperparameters` without `fit_hyperparameters`; `modeled_feasibility` together
    /// with `use_surrogate_constraints`. `history_limit == Some(0)` is valid and keeps no record.
    /// DesignOptPy also rejects `modeled_feasibility` with its analytic acquisition gradient; the
    /// native solver has no such option, so that check has no counterpart here. The problem
    /// checks of modeled feasibility and of warm starts run in the solver.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("initial_evaluations", self.initial_evaluations),
            ("trial_batch_size", self.trial_batch_size),
            ("evaluate_from_batch", self.evaluate_from_batch),
            ("history_stride", self.history_stride),
            (
                "hyperparameter_max_iterations",
                self.hyperparameter_max_iterations,
            ),
            (
                "acquisition_max_iterations",
                self.acquisition_max_iterations,
            ),
        ] {
            if value == 0 {
                return input_error(&format!("{name} must be positive"));
            }
        }
        if self.evaluate_from_batch > self.trial_batch_size {
            return input_error("evaluate_from_batch must not exceed trial_batch_size");
        }
        if self.max_training_samples == Some(0) {
            return input_error("max_training_samples must be positive when supplied");
        }
        let nonnegative = [
            ("initial_exploration", Some(self.initial_exploration)),
            ("constraint_tolerance", self.constraint_tolerance),
            ("noise", self.noise),
            (
                "noise_standard_deviation_lower_bound",
                self.noise_standard_deviation_lower_bound,
            ),
        ];
        for (name, value) in nonnegative {
            if value.is_some_and(|value| !(value.is_finite() && value >= 0.0)) {
                return input_error(&format!("{name} must be finite and nonnegative"));
            }
        }
        let positive = [
            ("kernel_length_scale", self.kernel_length_scale),
            ("signal_variance", self.signal_variance),
            ("rational_quadratic_alpha", self.rational_quadratic_alpha),
        ];
        for (name, value) in positive {
            if value.is_some_and(|value| !(value.is_finite() && value > 0.0)) {
                return input_error(&format!("{name} must be finite and positive"));
            }
        }
        if self.rational_quadratic_alpha.is_some()
            && self.kernel != GaussianKernel::RationalQuadratic
        {
            return input_error(
                "rational_quadratic_alpha applies only to kernel rational_quadratic",
            );
        }
        if self.objective_threshold.is_nan() {
            return input_error("objective_threshold must not be NaN");
        }
        for (name, value) in [
            ("max_model_fits", self.max_model_fits),
            ("max_acquisition_rows", self.max_acquisition_rows),
        ] {
            if value == Some(0) {
                return input_error(&format!("{name} must be positive when supplied"));
            }
        }
        if self.warm_start_hyperparameters && !self.fit_hyperparameters {
            return input_error("warm_start_hyperparameters requires fit_hyperparameters");
        }
        if self.modeled_feasibility && self.use_surrogate_constraints {
            return input_error("modeled_feasibility and use_surrogate_constraints are exclusive");
        }
        Ok(())
    }

    /// Return the fit options of every built-in model of this run.
    ///
    /// Output: the covariance start (or fixed) values, the kernel and basis families, the
    /// hyperparameter switch, the noise bound, and the likelihood-search limit of these options.
    /// `fit_bayesian_model` calls `GaussianProcess::fit` with them; a warm start replaces the start
    /// values first. A `ModelTrainer` that calls `GaussianProcess::fit` with the same window and
    /// these options fits the same model as the built-in fit without a warm start.
    pub fn fit_options(&self) -> GaussianProcessFitOptions {
        GaussianProcessFitOptions {
            length_scale: self.kernel_length_scale,
            signal_variance: self.signal_variance,
            noise: self.noise,
            kernel: self.kernel,
            basis: self.basis,
            rational_quadratic_alpha: self.rational_quadratic_alpha,
            optimize_hyperparameters: self.fit_hyperparameters,
            noise_standard_deviation_lower_bound: self.noise_standard_deviation_lower_bound,
            max_iterations: self.hyperparameter_max_iterations,
        }
    }
}

/// Record one acquisition search, the evaluated batch, and the refit. `iteration` is one-based.
///
/// The scores come from `previous_surrogate` and `previous_best_value`; `surrogate` is the model
/// refitted after this iteration's evaluations. An iteration whose search returned only known
/// designs has zero evaluated rows; its `surrogate` is the unchanged current model.
#[derive(Clone)]
pub struct BayesianIteration {
    /// One-based iteration number.
    pub iteration: usize,
    /// Incumbent design after this iteration.
    pub point: Array1<f64>,
    /// Incumbent objective after this iteration.
    pub objective_value: f64,
    /// Exploration offset of this acquisition.
    pub exploration: f64,
    /// Trial starts, `(trial_batch_size, d)`, or `(0, d)` when `retain_trial_points` is false.
    pub trial_points: Array2<f64>,
    /// Clipped candidates, one per start, or `(0, d)` when `retain_trial_points` is false.
    pub candidate_points: Array2<f64>,
    /// Acquisition score of each candidate under the pre-evaluation model. Always kept.
    pub predicted_improvement: Array1<f64>,
    /// One output per trial start, in start order; empty when `retain_trial_points` is false.
    pub acquisition_optimizer_outputs: Vec<AcquisitionOptimizerOutput>,
    /// Rows evaluated in this iteration, `(0, d)` when no new candidate existed.
    pub evaluated_points: Array2<f64>,
    /// Objective of each evaluated row.
    pub evaluated_objectives: Array1<f64>,
    /// Model after this iteration's evaluations, or `None` when `retain_surrogates` is false or after a
    /// denied refit: the model-fit budget had no fit left for the refit after this iteration's
    /// evaluations (`BayesianOptions::max_model_fits`). The loop then stops after this record with
    /// `MaxModelFits`, or with `Stopped` when the stop callback requests a stop at this record (the
    /// stop check runs first). A fresh final observation can still change the final status, so the
    /// status does not identify a denied refit. The models of the earlier records stay.
    pub surrogate: Option<Rc<dyn SurrogateModel>>,
    /// Model used for the scores, or `None` when `retain_surrogates` is false.
    pub previous_surrogate: Option<Rc<dyn SurrogateModel>>,
    /// Incumbent objective used for the scores.
    pub previous_best_value: f64,
    /// Number of observations before this iteration, independent of history retention.
    pub evaluation_offset: usize,
    /// `Some(Latent)` for the built-in acquisitions, `None` for a custom acquisition.
    pub acquisition_uncertainty_kind: Option<UncertaintyKind>,
    /// Observations used by the refit after this iteration, or `None` when no refit followed:
    /// either no later acquisition needed it and `retain_surrogates` is false, or the model-fit budget
    /// denied it (a denied refit, also with `retain_surrogates` true, with any final status; see
    /// `surrogate`).
    pub training_sample_count: Option<usize>,
    /// Score that the acquisition search optimized and `predicted_improvement` holds: `Acquisition`
    /// without modeled feasibility, `FeasibilityWeighted` (the acquisition times the probability of
    /// feasibility) with a feasible observation, and `Feasibility` (the probability alone) without one.
    pub acquisition_kind: BayesianAcquisitionKind,
    /// Probability of feasibility at each candidate, shape `(n_candidates,)`, values in `[0, 1]`: the
    /// values that the search score used. Kept also when `retain_trial_points` is false, as
    /// `predicted_improvement`. `None` without modeled feasibility.
    pub predicted_feasibility: Option<Array1<f64>>,
    /// Feasibility model of this acquisition: the inequality models fitted at the start of the
    /// iteration and their tolerances. It redraws the exact score that the search optimized. Kept
    /// when `retain_surrogates` is true and modeled feasibility is on, else `None` (the retention rule
    /// of `previous_surrogate`). Tradeoff: each retained record keeps one model per inequality column.
    pub previous_feasibility_model: Option<FeasibilityModel>,
}

impl fmt::Debug for BayesianIteration {
    /// Format the numerical evidence without the models, which need not implement `Debug`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BayesianIteration")
            .field("iteration", &self.iteration)
            .field("point", &self.point)
            .field("objective_value", &self.objective_value)
            .field("exploration", &self.exploration)
            .field("trial_points", &self.trial_points)
            .field("candidate_points", &self.candidate_points)
            .field("predicted_improvement", &self.predicted_improvement)
            .field(
                "acquisition_optimizer_outputs",
                &self.acquisition_optimizer_outputs,
            )
            .field("evaluated_points", &self.evaluated_points)
            .field("evaluated_objectives", &self.evaluated_objectives)
            .field("previous_best_value", &self.previous_best_value)
            .field("evaluation_offset", &self.evaluation_offset)
            .field(
                "acquisition_uncertainty_kind",
                &self.acquisition_uncertainty_kind,
            )
            .field("training_sample_count", &self.training_sample_count)
            .field("acquisition_kind", &self.acquisition_kind)
            .field("predicted_feasibility", &self.predicted_feasibility)
            .field(
                "previous_feasibility_model",
                &self.previous_feasibility_model,
            )
            .finish_non_exhaustive()
    }
}

/// Return the observations, the selected observation, the models, and the evidence of a run.
///
/// `Ok` means that the solver returned an outcome, not that it converged. `success` and
/// `converged()` require a feasible objective-threshold result. `useful_completion` also accepts a
/// finite feasible incumbent at the iteration limit or at a no-new-design stop.
#[derive(Clone)]
pub struct BayesianOptimizationResult {
    /// Returned design: the selected observation, or the first planned design when the budget
    /// denied the initial batch.
    pub point: Array1<f64>,
    /// Objective of the selected observation, or `None` when no observation exists.
    pub objective_value: Option<f64>,
    /// Incumbent after the initial batch.
    pub initial_point: Array1<f64>,
    /// Incumbent objective after the initial batch, or `None` when no observation exists.
    pub initial_objective_value: Option<f64>,
    /// Final status, including the budget and fresh-observation statuses.
    pub status: OptimizationStatus,
    /// Loop termination. It differs from `status` only when the budget denied the requested
    /// fresh final observation.
    pub solver_status: OptimizationStatus,
    /// True only for `ObjectiveThreshold` with a feasible selected observation.
    pub success: bool,
    /// True for a finite feasible incumbent at `ObjectiveThreshold`, `MaxIterations`,
    /// `NoFeasibleStep`, or `FinalObjectiveThresholdFailed`, also when `success` is false.
    pub useful_completion: bool,
    /// Box membership and feasibility of the selected observation under the run tolerances, or
    /// `None` when no observation exists or the budget denied the requested fresh observation.
    pub feasible: Option<bool>,
    /// Largest raw excess (tolerance zero) of the selected observation: its largest positive
    /// inequality or absolute equality residual (`ConstraintResiduals::violation`). It is in
    /// residual units, `Some(0.0)` for a problem without constraints, and `None` when `feasible`
    /// is `None`. It reads the same row as `feasible`, so with one shared tolerance `t` a
    /// feasible design has `constraint_violation <= t`. The returned design lies in the box, so no
    /// bound excess adds to it.
    pub constraint_violation: Option<f64>,
    /// Human-readable termination evidence.
    pub message: String,
    /// Completed acquisition iterations, independent of history retention.
    pub n_iterations: usize,
    /// Actual objective and constraint rows and batches of the run ledger, including direct
    /// acquisition queries and the fresh final observation.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds of the whole call.
    pub elapsed_seconds: f64,
    /// Retained iteration records in iteration order.
    pub history: Vec<BayesianIteration>,
    /// Every observation row, including a fresh final observation as the last row.
    pub evaluated_points: Array2<f64>,
    /// Objective of each observation.
    pub evaluated_objectives: Array1<f64>,
    /// Residuals of each observation; empty vectors for a problem without constraints.
    pub evaluated_constraints: Vec<ConstraintResiduals>,
    /// Tolerances of the problem's constraints, or `None` without constraints and when the
    /// residual widths of omitted tolerances were never observed.
    pub constraint_tolerances: Option<ConstraintTolerances>,
    /// Zero-based row of the returned observation, or `None` when no observation exists.
    pub selected_observation_index: Option<usize>,
    /// Objective model of the observations (excluding a fresh final observation), or `None` when
    /// `retain_surrogates` is false, no model was fitted, or the run ended after a denied refit: the
    /// model-fit budget had no fit left for the refit after the last batch, so no model describes all
    /// observations. The loop then stops with `MaxModelFits`, or with `Stopped` when the stop callback
    /// requests a stop at that last record (the stop check runs first). A fresh final observation can
    /// still change the final status, so the status does not identify a denied refit. The earlier
    /// retained models stay available, in `initial_surrogate` and in the `surrogate` of the earlier
    /// records.
    pub surrogate: Option<Rc<dyn SurrogateModel>>,
    /// Objective model of the initial observations, or `None` when no model was kept.
    pub initial_surrogate: Option<Rc<dyn SurrogateModel>>,
    /// Initial design after sampling and deduplication, or `None` when no observation exists.
    pub initial_points: Option<Array2<f64>>,
    /// Objective threshold of the run.
    pub objective_threshold: f64,
    /// Uniform tolerance override of the run, or `None` for the problem's tolerances.
    pub constraint_tolerance: Option<f64>,
    /// Observations used by the last objective fit, or `None` when the run fitted no model. After a
    /// denied refit (see `surrogate`, with any final status), the last fit is the one before the last
    /// batch, so the count belongs to a model that `surrogate` does not hold.
    pub training_sample_count: Option<usize>,
    /// `None` without a requested fresh final observation; `Some(true)` when the returned
    /// observation is the fresh one; `Some(false)` when the budget denied it.
    pub final_reevaluated: Option<bool>,
    /// Copy of the generator before the first draw of this run, when the generator is a
    /// `ChaCha8Rng`. Passing a clone of it as the generator, with the same inputs, options, and
    /// deterministic callbacks, repeats the run. `None` for another generator type. Native seeds
    /// do not reproduce NumPy samples.
    pub initial_rng_state: Option<ChaCha8Rng>,
    /// Model fits of the run: one call of the built-in fit or of `model_trainer` for one response
    /// column (the objective or one constraint column).
    pub model_fits: usize,
    /// Granted acquisition rows of the run: the designs at which the solver evaluated its search
    /// score (the negative acquisition given to the acquisition optimizer and the scoring of the
    /// candidates). With modeled feasibility, the probability at the same design belongs to the same row.
    pub acquisition_rows: usize,
}

impl BayesianOptimizationResult {
    /// Return whether a feasible objective threshold was reached: `success` and
    /// `status == ObjectiveThreshold`.
    pub fn converged(&self) -> bool {
        self.success && self.status == OptimizationStatus::ObjectiveThreshold
    }
}

impl fmt::Debug for BayesianOptimizationResult {
    /// Format the numerical evidence without the models, which need not implement `Debug`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BayesianOptimizationResult")
            .field("point", &self.point)
            .field("objective_value", &self.objective_value)
            .field("initial_point", &self.initial_point)
            .field("initial_objective_value", &self.initial_objective_value)
            .field("status", &self.status)
            .field("solver_status", &self.solver_status)
            .field("success", &self.success)
            .field("useful_completion", &self.useful_completion)
            .field("feasible", &self.feasible)
            .field("constraint_violation", &self.constraint_violation)
            .field("message", &self.message)
            .field("n_iterations", &self.n_iterations)
            .field("counts", &self.counts)
            .field("elapsed_seconds", &self.elapsed_seconds)
            .field("history", &self.history)
            .field("evaluated_points", &self.evaluated_points)
            .field("evaluated_objectives", &self.evaluated_objectives)
            .field("evaluated_constraints", &self.evaluated_constraints)
            .field("constraint_tolerances", &self.constraint_tolerances)
            .field(
                "selected_observation_index",
                &self.selected_observation_index,
            )
            .field("initial_points", &self.initial_points)
            .field("objective_threshold", &self.objective_threshold)
            .field("constraint_tolerance", &self.constraint_tolerance)
            .field("training_sample_count", &self.training_sample_count)
            .field("final_reevaluated", &self.final_reevaluated)
            .field("model_fits", &self.model_fits)
            .field("acquisition_rows", &self.acquisition_rows)
            .finish_non_exhaustive()
    }
}

/// Minimize an expensive bounded objective with Gaussian-process Bayesian optimization.
///
/// This entry point uses the native collaborators (`BayesianCallbacks::default()`). See
/// `bayesian_optimization_with_callbacks` for the inputs, the algorithm, and the result signals.
pub fn bayesian_optimization(
    problem: &mut PopulationProblem<'_, '_>,
    initial_design: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &BayesianOptions,
) -> Result<BayesianOptimizationResult> {
    bayesian_optimization_with_callbacks(
        problem,
        initial_design,
        rng,
        options,
        &mut BayesianCallbacks::default(),
    )
}

/// Minimize an expensive bounded objective with Gaussian-process Bayesian optimization and
/// caller-supplied collaborators.
///
/// # Inputs and outputs
///
/// `problem` binds the objective, the finite box, and optional constraints (inequalities
/// `c <= tolerance`, equalities `abs(h) <= tolerance`); `integer_variables` must be empty.
/// `initial_design` holds zero or more rows inside the box, at most `initial_evaluations`
/// (`None` or zero rows: all initial rows are sampled). `rng` is the caller's generator.
/// `callbacks` replaces native collaborators. The output holds every observation, the selected
/// observation, the models, the counts, and the retained records.
///
/// # Algorithm
///
/// 1. Sample the missing initial rows (phase `Initial`); unless repeats are allowed, sort the rows
///    lexicographically and remove exact duplicates. Evaluate the batch: the objective rows, then
///    the constraint rows. The incumbent is the lowest objective among the feasible rows, else
///    among all rows; ties keep the first row.
/// 2. Each iteration: stop at a feasible incumbent at or below `objective_threshold`; stop with
///    `MaxAcquisitionRows` when no acquisition row remains; stop with `MaxModelFits` when the fits of
///    the iteration (one objective fit for a stale model, one per constraint model) exceed the
///    remaining fits; refit a stale model on the newest `max_training_samples` rows; update the
///    exploration offset (iteration 2 onward, halving by default); sample `trial_batch_size` starts
///    (phase `Trial`); fit the surrogate constraint models (surrogate mode) or the inequality models
///    of `FeasibilityModel` (modeled feasibility); run one acquisition search per start; clip each
///    design to the box and score it; sort by score (descending, stable) and take the first
///    `evaluate_from_batch` candidates that differ exactly from every observation and from each
///    other; evaluate them; refit when models are kept and a fit remains; update the incumbent;
///    record; call the stop callback. No new candidate stops the run with `NoFeasibleStep` after a
///    record; a denied refit stops it with `MaxModelFits` after the record.
///
///    The search score of a design is the acquisition. With modeled feasibility it is the
///    acquisition times the probability of feasibility `PF` of `FeasibilityModel` when a feasible
///    observation exists, and `PF` alone otherwise; the search then has no constraint and makes no
///    constraint query, and the record names the score in `acquisition_kind`. Every evaluation of the
///    search score (in the acquisition search and for each candidate) is one acquisition row.
/// 3. Optionally evaluate the selected design once more (`reevaluate_final_candidate`) and return
///    that fresh observation. A fresh infeasible observation withdraws a threshold success with
///    `FinalFeasibilityFailed`; a fresh objective above the threshold with
///    `FinalObjectiveThresholdFailed`.
/// 4. Qualify the result: `feasible` is the box membership and the feasibility of the selected
///    row, and `constraint_violation` is the raw excess of that row; `success` and
///    `useful_completion` require `feasible == Some(true)`. No fresh constraint query runs.
///
/// # Budget and result signals
///
/// Every objective row, constraint row, direct acquisition query, and the fresh final observation
/// counts against `max_evaluations` and the ledger. A denied batch ends the run with
/// `MaxEvaluations`: a denied initial batch leaves no observation (`objective_value: None`,
/// `selected_observation_index: None`, `feasible: None`, `point` the first planned design); a
/// denial during an acquisition search or of the selected candidates keeps no record of that
/// iteration and does not count it. Invoked objective rows of a batch whose constraint rows were
/// denied stay counted.
///
/// Two work budgets of the surrogate are independent of the evaluation budget:
/// `max_model_fits` counts every model fit (`model_fits`) and `max_acquisition_rows` every granted
/// acquisition row (`acquisition_rows`). A denied acquisition row is an `Err` from the negative
/// acquisition seen by the acquisition optimizer; the solver checks its own denial flag after each
/// optimizer call, so a custom optimizer that ignores the error cannot continue the iteration. The
/// iteration then keeps no record and does not count, and the run ends with `MaxAcquisitionRows`.
/// `MaxModelFits` and `MaxAcquisitionRows` are neither successes nor useful completions.
///
/// # Errors
///
/// `InvalidInput` before any callback or draw for invalid options, integer variables,
/// `NonfiniteModelPolicy::Reject` constraints, a negative or nonfinite constraint tolerance, or
/// an invalid initial design. With `modeled_feasibility`: `"modeled_feasibility requires inequality
/// constraints"` without a constraint source or with a source without inequality rows, and
/// `"modeled_feasibility supports inequality constraints only"` with equality rows. Omitted
/// tolerances size the rows only at the first evaluation, so these two checks run again after the
/// initial evaluation and before the first fit. `Evaluation` for a nonfinite objective or residual,
/// or a callback output that breaks its contract (sampler rows, scores, optimizer design,
/// exploration offset, prediction length). Callback errors propagate.
pub fn bayesian_optimization_with_callbacks(
    problem: &mut PopulationProblem<'_, '_>,
    initial_design: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &BayesianOptions,
    callbacks: &mut BayesianCallbacks<'_>,
) -> Result<BayesianOptimizationResult> {
    let started = Instant::now();
    options.validate()?;
    let bounds: &DesignBox = problem.bounds;
    let dimension = bounds.dimension();
    let supplied = validate_problem(problem, initial_design, options)?;
    check_modeled_feasibility_source(problem, options)?;
    let initial_rng_state = (&*rng as &dyn std::any::Any)
        .downcast_ref::<ChaCha8Rng>()
        .cloned();
    let run = RunBudget {
        ledger: options
            .evaluation_ledger
            .clone()
            .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default())),
        max_evaluations: options.max_evaluations,
    };

    // Step 1: complete, deduplicate, and evaluate the initial design.
    let sampled = bayesian_samples(
        bounds,
        options.initial_evaluations - supplied.nrows(),
        rng,
        SamplingPhase::Initial,
        &mut callbacks.sampling_function,
    )?;
    let mut points = stack_rows(supplied.view(), sampled.view());
    if !options.allow_repeated_evaluations {
        points = unique_rows(points);
    }
    let initial_points = points.clone();
    let (mut objectives, mut constraints) = match observe(&run, problem, points.view())? {
        Observation::Recorded(objectives, constraints) => (objectives, constraints),
        Observation::Denied { channel, .. } => {
            return Ok(denied_initial_result(
                problem,
                &points,
                &run,
                options,
                format!("The evaluation budget denied the initial {channel} batch."),
                initial_rng_state,
                started,
            ));
        }
    };
    // The first residual records sized omitted tolerances, so the run tolerances are known now.
    let run_tolerances = run_tolerances(problem, options);
    let (inequality_columns, equality_columns) =
        run_tolerances.as_ref().map_or((0, 0), |tolerances| {
            (tolerances.inequality.len(), tolerances.equality.len())
        });
    if options.modeled_feasibility {
        // The second stage of the source check: every column width is known now, before any fit.
        check_modeled_widths(inequality_columns, equality_columns)?;
    }
    let mut feasible_rows = constraints
        .iter()
        .map(|residuals| observation_feasible(residuals, run_tolerances.as_ref()))
        .collect::<Result<Vec<bool>>>()?;
    let (mut best_index, mut feasible_exists) = incumbent(&objectives, &feasible_rows);
    let mut best_value = objectives[best_index];
    let initial_point = points.row(best_index).to_owned();
    let initial_objective_value = best_value;

    // Work counters of the surrogate: each fit of one response column is one model fit, and each
    // design at which the search score is evaluated is one acquisition row.
    let mut fits = ModelFits::new(options.warm_start_hyperparameters);
    let rows = AcquisitionRows::new(options.max_acquisition_rows);

    // Step 2: fit only when an acquisition needs the model or the options keep it. The initial fit
    // is always allowed: the model-fit budget is at least one.
    let mut model: Option<Rc<dyn SurrogateModel>> = None;
    let mut model_is_current = false;
    let mut training_sample_count = None;
    if options.retain_surrogates {
        let (fitted, count) = train_model(
            points.view(),
            objectives.view(),
            options,
            &mut callbacks.model_trainer,
            &mut fits,
            BayesianResponse::Objective,
        )?;
        model = Some(fitted);
        model_is_current = true;
        training_sample_count = Some(count);
    }
    let initial_model = model.clone();
    let built_in = !matches!(
        callbacks.acquisition_function,
        AcquisitionFunction::Custom(_)
    );
    let uncertainty_kind = built_in.then_some(UncertaintyKind::Latent);
    let residual_columns = run_tolerances
        .as_ref()
        .is_some_and(|tolerances| tolerances.inequality.len() + tolerances.equality.len() > 0);
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut status = OptimizationStatus::MaxIterations;
    let mut budget_message = String::new();
    let mut exploration = options.initial_exploration;

    // Step 3: acquisition iterations.
    for iteration in 1..=options.max_iterations {
        if feasible_exists && best_value <= options.objective_threshold {
            status = OptimizationStatus::ObjectiveThreshold;
            break;
        }
        if options
            .max_acquisition_rows
            .is_some_and(|limit| rows.granted() >= limit)
        {
            status = OptimizationStatus::MaxAcquisitionRows;
            break;
        }
        // The iteration needs one objective fit for a stale model and one fit per constraint
        // model. It starts only when all of them fit the budget.
        let constraint_fits = if options.modeled_feasibility {
            inequality_columns
        } else if options.use_surrogate_constraints && residual_columns {
            inequality_columns + equality_columns
        } else {
            0
        };
        let needed_fits = usize::from(model.is_none() || !model_is_current) + constraint_fits;
        if options
            .max_model_fits
            .is_some_and(|limit| fits.count.saturating_add(needed_fits) > limit)
        {
            status = OptimizationStatus::MaxModelFits;
            break;
        }
        // A stale model is refit before use. This iteration either ends the run or evaluates a
        // batch, which makes every model stale again, so the flag needs no update here.
        let current_model = match (&model, model_is_current) {
            (Some(current), true) => current.clone(),
            _ => {
                let (fitted, count) = train_model(
                    points.view(),
                    objectives.view(),
                    options,
                    &mut callbacks.model_trainer,
                    &mut fits,
                    BayesianResponse::Objective,
                )?;
                model = Some(fitted.clone());
                training_sample_count = Some(count);
                fitted
            }
        };
        if iteration > 1 {
            exploration = match callbacks.exploration_update.as_deref_mut() {
                None => exploration / 2.0,
                Some(update) => update(options.initial_exploration, exploration, iteration)?,
            };
            if !(exploration.is_finite() && exploration >= 0.0) {
                return evaluation_error(
                    "exploration_update must return a finite nonnegative value",
                );
            }
        }
        let trial_points = bayesian_samples(
            bounds,
            options.trial_batch_size,
            rng,
            SamplingPhase::Trial,
            &mut callbacks.sampling_function,
        )?;
        // Surrogate constraints fit every residual column; modeled feasibility fits the inequality
        // columns only.
        let constraint_models = if (options.use_surrogate_constraints
            || options.modeled_feasibility)
            && residual_columns
        {
            Some(constraint_models(
                &points,
                &constraints,
                options,
                &mut callbacks.model_trainer,
                &mut fits,
                options.use_surrogate_constraints,
            )?)
        } else {
            None
        };
        // Modeled feasibility bundles the inequality models and the run tolerances of this
        // iteration, so the search, the record, and the frames use one formula for `PF`.
        let feasibility_model = match (&constraint_models, &run_tolerances) {
            (Some((inequality, _)), Some(tolerances)) if options.modeled_feasibility => Some(
                FeasibilityModel::new(inequality.clone(), tolerances.inequality.clone())?,
            ),
            _ => None,
        };
        let acquisition_kind = match (&feasibility_model, feasible_exists) {
            (None, _) => BayesianAcquisitionKind::Acquisition,
            (Some(_), true) => BayesianAcquisitionKind::FeasibilityWeighted,
            (Some(_), false) => BayesianAcquisitionKind::Feasibility,
        };
        let score = SearchScore {
            model: &current_model,
            current_best: best_value,
            exploration,
            feasibility: feasibility_model.as_ref(),
            feasible_exists,
            rows: &rows,
        };
        let mut candidate_points = Array2::zeros((options.trial_batch_size, dimension));
        let mut improvements = Array1::zeros(options.trial_batch_size);
        let mut feasibility_values = Array1::from_elem(options.trial_batch_size, f64::NAN);
        let mut optimizer_outputs = Vec::with_capacity(options.trial_batch_size);
        // A failed reservation of a direct query sets this flag; the sticky ledger flag alone
        // could come from enclosing work on a shared ledger.
        let query_denied = Cell::new(false);
        for (index, start) in trial_points.rows().into_iter().enumerate() {
            let returned = {
                let acquisition = &mut callbacks.acquisition_function;
                let score = &score;
                // Each call is one acquisition row; a denied row returns an error.
                let mut negative_acquisition = |point: ArrayView1<'_, f64>| -> Result<f64> {
                    Ok(-score.evaluate(acquisition, point)?.0)
                };
                let mut direct = problem.constraints.as_deref_mut().map(|source| {
                    let run = &run;
                    let query_denied = &query_denied;
                    move |point: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
                        let Some(mut reservation) = run.reserve(0, 1) else {
                            query_denied.set(true);
                            return evaluation_error(
                                "the evaluation budget denied a direct acquisition constraint query",
                            );
                        };
                        reservation.begin_constraints(1)?;
                        source.evaluate(point)
                    }
                });
                let mut surrogate = constraint_models
                    .as_ref()
                    .filter(|_| options.use_surrogate_constraints)
                    .map(|(inequality, equality)| {
                        move |point: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
                            ConstraintResiduals::new(
                                predicted_means(inequality, point)?,
                                predicted_means(equality, point)?,
                            )
                        }
                    });
                // Modeled feasibility replaces every constraint of the acquisition search.
                let constrained_search = residual_columns && !options.modeled_feasibility;
                let search_constraints: Option<&mut ResidualQuery<'_>> = if !constrained_search {
                    None
                } else if let Some(surrogate) = surrogate.as_mut() {
                    Some(surrogate)
                } else {
                    direct
                        .as_mut()
                        .map(|direct| direct as &mut ResidualQuery<'_>)
                };
                let mut acquisition_problem = AcquisitionProblem {
                    negative_acquisition: &mut negative_acquisition,
                    start,
                    bounds,
                    constraints: search_constraints,
                    constraint_tolerances: if constrained_search {
                        run_tolerances.as_ref()
                    } else {
                        None
                    },
                };
                match callbacks.acquisition_optimizer.as_deref_mut() {
                    None => acquisition::sequential_quadratic_search(
                        &mut acquisition_problem,
                        options.acquisition_max_iterations,
                    ),
                    Some(optimizer) => optimizer(&mut acquisition_problem),
                }
            };
            // A denied query or acquisition row ends the run, whether the optimizer returned Ok or
            // Err: the solver flags decide, so a custom optimizer that ignores the error cannot
            // continue the iteration.
            if query_denied.get() || rows.denied() {
                break;
            }
            let output = returned?;
            if output.design.len() != dimension
                || output.design.iter().any(|value| !value.is_finite())
            {
                return evaluation_error(
                    "acquisition_optimizer must return one finite design vector",
                );
            }
            output.validate().map_err(as_evaluation)?;
            let candidate = Array1::from_iter(
                output
                    .design
                    .iter()
                    .zip(bounds.lower().iter().zip(bounds.upper()))
                    .map(|(&value, (&lower, &upper))| value.clamp(lower, upper)),
            );
            let scored = score.evaluate(&mut callbacks.acquisition_function, candidate.view());
            if rows.denied() {
                break;
            }
            (improvements[index], feasibility_values[index]) = scored?;
            candidate_points.row_mut(index).assign(&candidate);
            optimizer_outputs.push(output);
        }
        if query_denied.get() {
            status = OptimizationStatus::MaxEvaluations;
            budget_message = "The evaluation budget denied a constraints batch of 1 rows during \
                              the acquisition search."
                .into();
            break;
        }
        if rows.denied() {
            // The denied iteration keeps no record and does not count; its fits stay counted.
            status = OptimizationStatus::MaxAcquisitionRows;
            break;
        }
        let predicted_feasibility = feasibility_model.is_some().then_some(feasibility_values);
        let retained_feasibility_model = feasibility_model.filter(|_| options.retain_surrogates);
        if improvements
            .iter()
            .any(|value| !(value.is_finite() && *value >= 0.0))
        {
            return evaluation_error(
                "acquisition_function must return finite nonnegative predicted improvement",
            );
        }
        let selected = select_candidates(&candidate_points, &improvements, &points, options);
        let retained = |rows: Array2<f64>| {
            if options.retain_trial_points {
                rows
            } else {
                Array2::zeros((0, dimension))
            }
        };
        let retained_outputs = |outputs: Vec<AcquisitionOptimizerOutput>| {
            if options.retain_trial_points {
                outputs
            } else {
                Vec::new()
            }
        };
        if selected.nrows() == 0 {
            // The search ran, but every candidate is known. This iteration counts and keeps a
            // record; the incumbent and the model stay.
            completed = iteration;
            let kept = options.retain_surrogates.then(|| current_model.clone());
            let record = BayesianIteration {
                iteration,
                point: points.row(best_index).to_owned(),
                objective_value: best_value,
                exploration,
                trial_points: retained(trial_points),
                candidate_points: retained(candidate_points),
                predicted_improvement: improvements,
                acquisition_optimizer_outputs: retained_outputs(optimizer_outputs),
                evaluated_points: Array2::zeros((0, dimension)),
                evaluated_objectives: Array1::zeros(0),
                surrogate: kept.clone(),
                previous_surrogate: kept,
                previous_best_value: best_value,
                evaluation_offset: points.nrows(),
                acquisition_uncertainty_kind: uncertainty_kind,
                training_sample_count: training_sample_count.filter(|_| options.retain_surrogates),
                acquisition_kind,
                predicted_feasibility,
                previous_feasibility_model: retained_feasibility_model,
            };
            // A stop request of the completed iteration takes priority.
            let stop = request_stop(&mut callbacks.stop_callback, &record);
            retain_record(&mut history, record, options);
            status = if stop {
                OptimizationStatus::Stopped
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
        let previous_best_value = best_value;
        let evaluation_offset = points.nrows();
        let (new_objectives, new_constraints) = match observe(&run, problem, selected.view())? {
            Observation::Recorded(objectives, constraints) => (objectives, constraints),
            Observation::Denied { channel, rows } => {
                status = OptimizationStatus::MaxEvaluations;
                budget_message = format!(
                    "The evaluation budget denied a {channel} batch of {rows} rows of the \
                     selected candidates."
                );
                break;
            }
        };
        for residuals in &new_constraints {
            feasible_rows.push(observation_feasible(residuals, run_tolerances.as_ref())?);
        }
        points = stack_rows(points.view(), selected.view());
        objectives = concatenate(Axis(0), &[objectives.view(), new_objectives.view()])
            .expect("objective vectors are one-dimensional");
        constraints.extend(new_constraints);
        // The model no longer covers the newest observations. Refit now only for kept models;
        // otherwise the next acquisition, if any, refits at its start. A refit beyond the model-fit
        // budget is skipped (a denied refit); the run stops after this record.
        model_is_current = false;
        let mut record_training_count = None;
        let refit_denied = options.retain_surrogates
            && options
                .max_model_fits
                .is_some_and(|limit| fits.count >= limit);
        if options.retain_surrogates && !refit_denied {
            let (fitted, count) = train_model(
                points.view(),
                objectives.view(),
                options,
                &mut callbacks.model_trainer,
                &mut fits,
                BayesianResponse::Objective,
            )?;
            model = Some(fitted);
            model_is_current = true;
            training_sample_count = Some(count);
            record_training_count = Some(count);
        }
        (best_index, feasible_exists) = incumbent(&objectives, &feasible_rows);
        best_value = objectives[best_index];
        let record = BayesianIteration {
            iteration,
            point: points.row(best_index).to_owned(),
            objective_value: best_value,
            exploration,
            trial_points: retained(trial_points),
            candidate_points: retained(candidate_points),
            predicted_improvement: improvements,
            acquisition_optimizer_outputs: retained_outputs(optimizer_outputs),
            evaluated_points: selected,
            evaluated_objectives: new_objectives,
            // A denied refit leaves no model that describes all observations.
            surrogate: model
                .clone()
                .filter(|_| options.retain_surrogates && !refit_denied),
            previous_surrogate: options.retain_surrogates.then_some(current_model),
            previous_best_value,
            evaluation_offset,
            acquisition_uncertainty_kind: uncertainty_kind,
            training_sample_count: record_training_count,
            acquisition_kind,
            predicted_feasibility,
            previous_feasibility_model: retained_feasibility_model,
        };
        completed = iteration;
        let stop = request_stop(&mut callbacks.stop_callback, &record);
        retain_record(&mut history, record, options);
        if stop {
            status = OptimizationStatus::Stopped;
            break;
        }
        if refit_denied {
            status = OptimizationStatus::MaxModelFits;
            break;
        }
    }
    if status == OptimizationStatus::MaxIterations
        && feasible_exists
        && best_value <= options.objective_threshold
    {
        status = OptimizationStatus::ObjectiveThreshold;
    }
    // The returned model must describe all observations. With kept models, every batch was refit
    // unless the model-fit budget denied the refit; without them, no model is returned.
    let final_model = model.filter(|_| options.retain_surrogates && model_is_current);

    // Step 4: optionally replace the selected observation by a fresh complete observation. For a
    // noisy or stateful objective, only a fresh observation shows that the design still meets the
    // target. It does not refit the kept models.
    let mut solver_status = status;
    let mut final_reevaluated = None;
    if options.reevaluate_final_candidate {
        let fresh_point = points
            .slice_axis(Axis(0), Slice::from(best_index..best_index + 1))
            .to_owned();
        match observe(&run, problem, fresh_point.view())? {
            Observation::Denied { .. } => {
                final_reevaluated = Some(false);
                status = OptimizationStatus::MaxEvaluations;
                budget_message = "The evaluation budget denied the requested fresh final \
                                  observation; the result keeps the selected observation without \
                                  final feasibility evidence."
                    .into();
            }
            Observation::Recorded(fresh_objectives, fresh_constraints) => {
                final_reevaluated = Some(true);
                feasible_exists =
                    observation_feasible(&fresh_constraints[0], run_tolerances.as_ref())?;
                feasible_rows.push(feasible_exists);
                points = stack_rows(points.view(), fresh_point.view());
                objectives = concatenate(Axis(0), &[objectives.view(), fresh_objectives.view()])
                    .expect("objective vectors are one-dimensional");
                constraints.extend(fresh_constraints);
                best_index = points.nrows() - 1;
                best_value = fresh_objectives[0];
                let fresh_threshold_reached =
                    feasible_exists && best_value <= options.objective_threshold;
                if solver_status == OptimizationStatus::ObjectiveThreshold && !feasible_exists {
                    status = OptimizationStatus::FinalFeasibilityFailed;
                } else if solver_status == OptimizationStatus::ObjectiveThreshold
                    && !fresh_threshold_reached
                {
                    status = OptimizationStatus::FinalObjectiveThresholdFailed;
                } else if fresh_threshold_reached && solver_status != OptimizationStatus::Stopped {
                    // A stop request keeps Stopped and claims no success.
                    status = OptimizationStatus::ObjectiveThreshold;
                }
                solver_status = status;
            }
        }
    }
    let loop_useful = feasible_exists
        && best_value.is_finite()
        && matches!(
            status,
            OptimizationStatus::ObjectiveThreshold
                | OptimizationStatus::MaxIterations
                | OptimizationStatus::NoFeasibleStep
                | OptimizationStatus::FinalObjectiveThresholdFailed
        );
    // Final qualification from the selected observation, without a fresh constraint query. The
    // threshold status requires a feasible incumbent under the same tolerances, so this check
    // cannot withdraw it; it guards `success` and `useful_completion`.
    let point = points.row(best_index).to_owned();
    let feasible = (final_reevaluated != Some(false)).then(|| {
        feasible_rows[best_index]
            && bounds
                .contains(point.view().insert_axis(Axis(0)))
                .is_ok_and(|inside| inside[0])
    });
    // The raw excess comes from the same selected row as the verdict, and is unavailable with it.
    let constraint_violation = feasible.map(|_| constraints[best_index].violation());
    Ok(BayesianOptimizationResult {
        point,
        objective_value: Some(best_value),
        initial_point,
        initial_objective_value: Some(initial_objective_value),
        status,
        solver_status,
        success: status == OptimizationStatus::ObjectiveThreshold && feasible == Some(true),
        useful_completion: loop_useful && feasible == Some(true),
        feasible,
        constraint_violation,
        message: status_message(status, &budget_message),
        n_iterations: completed,
        counts: run.ledger.counts(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
        evaluated_points: points,
        evaluated_objectives: objectives,
        evaluated_constraints: constraints,
        constraint_tolerances: source_tolerances(problem),
        selected_observation_index: Some(best_index),
        surrogate: final_model,
        initial_surrogate: initial_model,
        initial_points: Some(initial_points),
        objective_threshold: options.objective_threshold,
        constraint_tolerance: options.constraint_tolerance,
        training_sample_count,
        final_reevaluated,
        initial_rng_state,
        model_fits: fits.count,
        acquisition_rows: rows.granted(),
    })
}

/// Return an `InvalidInput` error with `message`.
fn input_error<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Return an `Evaluation` error with `message`: a callback broke its output contract.
fn evaluation_error<T>(message: &str) -> Result<T> {
    Err(DesignOptError::Evaluation(message.into()))
}

/// Convert the record check of a callback output into the `Evaluation` error of a broken contract.
fn as_evaluation(error: DesignOptError) -> DesignOptError {
    match error {
        DesignOptError::InvalidInput(message) => DesignOptError::Evaluation(message),
        other => other,
    }
}

/// Check the problem and the initial design before any callback, and return the supplied rows.
///
/// Errors (`InvalidInput`): integer variables, constraints with `NonfiniteModelPolicy::Reject`
/// (the solver has no rejected-design state), a negative or nonfinite source constraint
/// tolerance, more rows than `initial_evaluations`, a row of another width, or a row outside
/// the box.
fn validate_problem(
    problem: &PopulationProblem<'_, '_>,
    initial_design: Option<ArrayView2<'_, f64>>,
    options: &BayesianOptions,
) -> Result<Array2<f64>> {
    if !problem.integer_variables.is_empty() {
        return input_error("bayesian_optimization requires continuous variables");
    }
    if let Some(constraints) = problem.constraints.as_ref() {
        if constraints.nonfinite_policy == NonfiniteModelPolicy::Reject {
            return input_error("bayesian_optimization requires finite model values");
        }
        // `tolerances` is a public field, so check it again at this solver boundary. An omitted
        // tolerance is still empty here and passes; the first residual record sizes it.
        ConstraintTolerances::new(
            constraints.tolerances.inequality.clone(),
            constraints.tolerances.equality.clone(),
        )?;
    }
    let dimension = problem.bounds.dimension();
    let supplied =
        initial_design.map_or_else(|| Array2::zeros((0, dimension)), |rows| rows.to_owned());
    if supplied.nrows() > options.initial_evaluations {
        return input_error("initial designs cannot exceed initial_evaluations");
    }
    if supplied.ncols() != dimension {
        return input_error("initial designs must have one column per design variable");
    }
    if problem
        .bounds
        .contains(supplied.view())?
        .iter()
        .any(|inside| !inside)
    {
        return input_error("initial designs must be finite and lie inside the bounds");
    }
    Ok(supplied)
}

/// Check the constraint source of modeled feasibility before any callback.
///
/// Modeled feasibility needs a constraint source with inequality rows and without equality rows.
/// A source with omitted tolerances shows its widths only at the first evaluation; the solver then
/// checks them after the initial evaluation (`check_modeled_widths`). Without modeled feasibility,
/// the check accepts every problem. Errors: the `InvalidInput` texts of
/// `bayesian_optimization_with_callbacks`.
fn check_modeled_feasibility_source(
    problem: &PopulationProblem<'_, '_>,
    options: &BayesianOptions,
) -> Result<()> {
    if !options.modeled_feasibility {
        return Ok(());
    }
    match problem.constraints.as_ref() {
        None => input_error("modeled_feasibility requires inequality constraints"),
        Some(source) if source.rows_known() => check_modeled_widths(
            source.tolerances.inequality.len(),
            source.tolerances.equality.len(),
        ),
        Some(_) => Ok(()),
    }
}

/// Require at least one inequality column and no equality column for modeled feasibility.
fn check_modeled_widths(inequality: usize, equality: usize) -> Result<()> {
    if equality > 0 {
        input_error("modeled_feasibility supports inequality constraints only")
    } else if inequality == 0 {
        input_error("modeled_feasibility requires inequality constraints")
    } else {
        Ok(())
    }
}

/// Count the granted acquisition rows of a run and record a denied request.
///
/// One row is one design at which the solver evaluates its search score. A request beyond the
/// optional limit is denied before evaluation: it sets the sticky `denied` flag and returns an
/// error, and the solver checks the flag after each optimizer call.
struct AcquisitionRows {
    /// `BayesianOptions::max_acquisition_rows`.
    limit: Option<usize>,
    /// Rows granted so far.
    granted: Cell<usize>,
    /// True after a denied request.
    denied: Cell<bool>,
}

impl AcquisitionRows {
    /// Start the counter of a run with the optional limit.
    fn new(limit: Option<usize>) -> Self {
        Self {
            limit,
            granted: Cell::new(0),
            denied: Cell::new(false),
        }
    }

    /// Grant `count` rows, or deny them with `Evaluation` when they exceed the remaining rows.
    fn request(&self, count: usize) -> Result<()> {
        let total = self.granted.get().saturating_add(count);
        if self.limit.is_some_and(|limit| total > limit) {
            self.denied.set(true);
            return evaluation_error("the acquisition-row budget denied an acquisition request");
        }
        self.granted.set(total);
        Ok(())
    }

    /// Return the rows granted so far.
    fn granted(&self) -> usize {
        self.granted.get()
    }

    /// Return whether a request was denied.
    fn denied(&self) -> bool {
        self.denied.get()
    }
}

/// Hold the settings of the search score of one iteration.
struct SearchScore<'s> {
    /// Shared handle to the objective model fitted before this acquisition.
    model: &'s Rc<dyn SurrogateModel>,
    /// Incumbent objective: the lowest feasible observed objective, or the lowest observed
    /// objective when no observation is feasible.
    current_best: f64,
    /// Exploration offset of this iteration.
    exploration: f64,
    /// Inequality models of this iteration, or `None` without modeled feasibility.
    feasibility: Option<&'s FeasibilityModel>,
    /// Whether a feasible observation exists.
    feasible_exists: bool,
    /// Acquisition-row counter of the run.
    rows: &'s AcquisitionRows,
}

impl SearchScore<'_> {
    /// Return the search score of one design and its probability of feasibility.
    ///
    /// The method first requests one acquisition row, so a denied request evaluates nothing.
    /// Without a feasibility model, the score is the acquisition and the probability is NaN. With
    /// one, the score is the acquisition times the probability of feasibility when a feasible
    /// observation exists, and the probability alone otherwise. The probability at the same
    /// design belongs to the same row. Errors: the row denial, the acquisition error, or a
    /// feasibility-model error.
    fn evaluate(
        &self,
        acquisition: &mut AcquisitionFunction<'_>,
        point: ArrayView1<'_, f64>,
    ) -> Result<(f64, f64)> {
        self.rows.request(1)?;
        let Some(feasibility) = self.feasibility else {
            let value = single_score(
                acquisition,
                point,
                self.model,
                self.current_best,
                self.exploration,
            )?;
            return Ok((value, f64::NAN));
        };
        let probability = feasibility.probability(point.insert_axis(Axis(0)))?[0];
        if !self.feasible_exists {
            return Ok((probability, probability));
        }
        let value = single_score(
            acquisition,
            point,
            self.model,
            self.current_best,
            self.exploration,
        )?;
        Ok((value * probability, probability))
    }
}

/// Count the model fits of a run and keep the last model of each response for warm starts.
struct ModelFits {
    /// Fits so far: one per call of the built-in fit or of the trainer for one response column.
    count: usize,
    /// Keep the last model of each response (`BayesianOptions::warm_start_hyperparameters`).
    warm_start: bool,
    /// Last model of each response, from the built-in fit or from the trainer. It stays empty
    /// without warm starts, so every fit then has no previous model.
    previous: HashMap<BayesianResponse, Rc<dyn SurrogateModel>>,
}

impl ModelFits {
    /// Start the counter of a run; `warm_start` keeps the last model of each response.
    fn new(warm_start: bool) -> Self {
        Self {
            count: 0,
            warm_start,
            previous: HashMap::new(),
        }
    }
}

/// Hold the run ledger and the separate row cap of the options.
struct RunBudget {
    /// Ledger of this run, or a clone of the enclosing ledger.
    ledger: EvaluationLedger,
    /// Optional cap on the total rows recorded in the ledger.
    max_evaluations: Option<usize>,
}

impl RunBudget {
    /// Reserve a complete callback batch, or return `None` when the cap or the ledger denies it.
    fn reserve(
        &self,
        objective_rows: usize,
        constraint_rows: usize,
    ) -> Option<EvaluationReservation> {
        let rows = objective_rows.checked_add(constraint_rows)?;
        if self
            .max_evaluations
            .is_some_and(|limit| rows > limit.saturating_sub(self.ledger.counts().total()))
        {
            return None;
        }
        self.ledger.reserve(objective_rows, constraint_rows).ok()
    }
}

/// Result of one observation batch.
enum Observation {
    /// The objective values and the residual records, one per row.
    Recorded(Array1<f64>, Vec<ConstraintResiduals>),
    /// The budget denied a batch of `rows` rows of `channel` (`objective` or `constraints`).
    Denied {
        /// Callback kind of the denied batch.
        channel: &'static str,
        /// Requested rows of the denied batch.
        rows: usize,
    },
}

/// Evaluate one observation batch: reserve and evaluate the objective rows, then the constraint rows.
///
/// A denial before the objective adds no observation. A denial before the constraints keeps the
/// invoked objective rows in the counts and adds no observation. Row-batch callbacks receive the
/// batch in one call. Errors: `Evaluation` for a nonfinite objective, and every callback error.
fn observe(
    run: &RunBudget,
    problem: &mut PopulationProblem<'_, '_>,
    points: ArrayView2<'_, f64>,
) -> Result<Observation> {
    let rows = points.nrows();
    let Some(mut reservation) = run.reserve(rows, 0) else {
        return Ok(Observation::Denied {
            channel: "objective",
            rows,
        });
    };
    let objectives = objective_channel(&mut *problem.objective, points, &mut reservation)?;
    drop(reservation);
    if objectives.len() != rows || objectives.iter().any(|value| !value.is_finite()) {
        return evaluation_error("bayesian objective must return one finite scalar per point");
    }
    let constraints = match problem.constraints.as_deref_mut() {
        None => vec![empty_residuals(); rows],
        Some(source) => {
            let Some(mut reservation) = run.reserve(0, rows) else {
                return Ok(Observation::Denied {
                    channel: "constraints",
                    rows,
                });
            };
            source.evaluate_channel(points, &mut reservation)?
        }
    };
    Ok(Observation::Recorded(objectives, constraints))
}

/// Return the residual record of a problem without constraints.
fn empty_residuals() -> ConstraintResiduals {
    ConstraintResiduals {
        inequality: Array1::zeros(0),
        equality: Array1::zeros(0),
    }
}

/// Return the tolerances of the problem's constraints once their widths are known, else `None`.
fn source_tolerances(problem: &PopulationProblem<'_, '_>) -> Option<ConstraintTolerances> {
    problem
        .constraints
        .as_ref()
        .filter(|constraints| constraints.rows_known())
        .map(|constraints| constraints.tolerances.clone())
}

/// Return the feasibility tolerances of the run: the uniform override, or the source tolerances.
fn run_tolerances(
    problem: &PopulationProblem<'_, '_>,
    options: &BayesianOptions,
) -> Option<ConstraintTolerances> {
    let source = source_tolerances(problem)?;
    Some(match options.constraint_tolerance {
        None => source,
        Some(tolerance) => ConstraintTolerances {
            inequality: Array1::from_elem(source.inequality.len(), tolerance),
            equality: Array1::from_elem(source.equality.len(), tolerance),
        },
    })
}

/// Return whether every inequality is at most and every equality magnitude at most its tolerance.
fn observation_feasible(
    residuals: &ConstraintResiduals,
    tolerances: Option<&ConstraintTolerances>,
) -> Result<bool> {
    tolerances.map_or(Ok(true), |tolerances| residuals.feasible(tolerances))
}

/// Return the incumbent row and whether any row is feasible.
///
/// The incumbent is the lowest objective among the feasible rows, or among all rows when none is
/// feasible (an infeasible fallback with separate evidence). Ties keep the first row.
fn incumbent(objectives: &Array1<f64>, feasible: &[bool]) -> (usize, bool) {
    let any_feasible = feasible.contains(&true);
    let mut best: Option<usize> = None;
    for (index, &value) in objectives.iter().enumerate() {
        if (!any_feasible || feasible[index]) && best.is_none_or(|row| value < objectives[row]) {
            best = Some(index);
        }
    }
    (
        best.expect("every run holds at least one observation here"),
        any_feasible,
    )
}

/// Return `count` checked design rows from the default or the custom sampler.
///
/// A zero count returns a `(0, d)` matrix without a sampler call. The default sampler draws
/// independent uniform coordinates (`sample_box`). Errors: `Evaluation` when the rows have another
/// shape, a nonfinite value, or lie outside the box; and every sampler error.
fn bayesian_samples<R: Rng>(
    bounds: &DesignBox,
    count: usize,
    rng: &mut R,
    phase: SamplingPhase,
    sampler: &mut Option<&mut BayesianSampler<'_>>,
) -> Result<Array2<f64>> {
    if count == 0 {
        return Ok(Array2::zeros((0, bounds.dimension())));
    }
    let samples = match sampler.as_deref_mut() {
        None => sample_box(bounds, count, rng)?,
        Some(sampler) => sampler(bounds, count, rng, phase)?,
    };
    if samples.dim() != (count, bounds.dimension())
        || samples.iter().any(|value| !value.is_finite())
    {
        return evaluation_error(
            "sampling_function must return the requested number of finite bounded points",
        );
    }
    if bounds
        .contains(samples.view())?
        .iter()
        .any(|inside| !inside)
    {
        return evaluation_error("sampling_function returned points outside the design bounds");
    }
    Ok(samples)
}

/// Stack two row blocks of equal width.
fn stack_rows(first: ArrayView2<'_, f64>, second: ArrayView2<'_, f64>) -> Array2<f64> {
    concatenate(Axis(0), &[first, second]).expect("observation rows share the design width")
}

/// Sort rows lexicographically and remove exact duplicates, as `numpy.unique(axis=0)` does.
fn unique_rows(points: Array2<f64>) -> Array2<f64> {
    let mut rows: Vec<Vec<f64>> = points.rows().into_iter().map(|row| row.to_vec()).collect();
    rows.sort_by(|left, right| {
        left.iter()
            .zip(right)
            .map(|(a, b)| a.partial_cmp(b).expect("design rows are finite"))
            .find(|order| order.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    rows.dedup();
    let width = points.ncols();
    Array2::from_shape_fn((rows.len(), width), |(row, column)| rows[row][column])
}

/// Fit the objective or a constraint model to the newest training window, and count the fit.
///
/// Inputs: all observation rows, one response per row, the options, the optional trainer, the fit
/// counter of the run, and the response of the fit. Output: the model and the window size
/// `min(n, max_training_samples)`. The fit context holds the response and, with warm starts, the
/// last model of the same response (`None` at its first fit). The trainer receives the context;
/// without a trainer, `fit_bayesian_model` starts at the previous model. With warm starts, the new
/// model replaces the kept model of its response.
fn train_model(
    points: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
    options: &BayesianOptions,
    trainer: &mut Option<&mut ModelTrainer<'_>>,
    fits: &mut ModelFits,
    response: BayesianResponse,
) -> Result<(Rc<dyn SurrogateModel>, usize)> {
    fits.count += 1;
    let rows = points.nrows();
    let count = options
        .max_training_samples
        .map_or(rows, |limit| limit.min(rows));
    let window = Slice::from(rows - count..);
    let window_points = points.slice_axis(Axis(0), window);
    let window_values = values.slice_axis(Axis(0), window);
    let context = BayesianFitContext {
        response,
        previous: fits.previous.get(&response),
    };
    let model: Rc<dyn SurrogateModel> = match trainer.as_deref_mut() {
        Some(trainer) => trainer(window_points, window_values, options, &context)?,
        None => Rc::new(fit_bayesian_model(
            window_points,
            window_values,
            options,
            context.previous.map(|model| model.as_ref()),
        )?),
    };
    if fits.warm_start {
        fits.previous.insert(response, Rc::clone(&model));
    }
    Ok((model, count))
}

/// Fit one Gaussian process with the model-fit policy of the Bayesian solver.
///
/// This function is the built-in model fit of `bayesian_optimization_with_callbacks`, for the
/// objective and for each constraint column. It calls `GaussianProcess::fit` with
/// `BayesianOptions::fit_options`: the start values `kernel_length_scale`, `signal_variance`,
/// `noise`, and `rational_quadratic_alpha`; the switch `fit_hyperparameters`; the
/// `noise_standard_deviation_lower_bound`; the iteration limit `hyperparameter_max_iterations`;
/// and the `kernel` and `basis` families. It reads no other field. The caller chooses the training
/// rows: the solver passes its training window (`max_training_samples`).
///
/// With `previous` (a warm start), the fitted `length_scale`, `signal_variance`, and `noise` of
/// `previous` replace the configured start values. When `options.kernel` and the kernel of
/// `previous` are both `RationalQuadratic`, the fitted shape of `previous` also replaces the
/// configured shape start. With `fit_hyperparameters` false, the start values are the fixed
/// settings, so the settings of `previous` are then used without a fit.
///
/// A `ModelTrainer` that returns this fit with `context.previous` reproduces the built-in fit of
/// the solver exactly, with and without `warm_start_hyperparameters`. A trainer can also wrap or
/// post-process the returned model and keep the warm start of the built-in fit.
///
/// # Inputs and outputs
///
/// `points` holds finite training designs `(n_samples, n_variables)`, one design per row, and
/// `values` one finite response per row. `options` supplies the fit settings listed above.
/// `previous` is the previous fit of the same response, read through
/// `SurrogateModel::gaussian_process`, or `None` for the configured start values. The output is a
/// model of the family of `options`, fitted to `points` and `values`.
///
/// # Errors
///
/// `InvalidInput` for options that `BayesianOptions::validate` rejects, `"previous must be a
/// GaussianProcess or None"` for a `previous` without a Gaussian process, and the input errors of
/// `GaussianProcess::fit` (training data and start values). `Numerical` when the standardization
/// leaves the float64 range or the starting covariance is not positive definite.
///
/// # Theory of the warm start
///
/// The fitted values of `previous` belong to the standardized coordinates of its own training
/// rows. This fit standardizes with the current rows, so the start lies near, not at, the previous
/// optimum. The likelihood search then usually needs fewer evaluations. It can also stay in the
/// basin of the previous optimum, so the fitted model can differ from a fit with the configured
/// starts. Tradeoff: in a run, the selected designs and the work counts can change too.
/// DesignOptPy has the same function, rule, and error text (`fit_bayesian_model`).
pub fn fit_bayesian_model(
    points: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
    options: &BayesianOptions,
    previous: Option<&dyn SurrogateModel>,
) -> Result<GaussianProcess> {
    options.validate()?;
    let mut fit_options = options.fit_options();
    if let Some(previous) = previous {
        let Some(previous) = previous.gaussian_process() else {
            return input_error("previous must be a GaussianProcess or None.");
        };
        fit_options.length_scale = Some(previous.length_scale());
        fit_options.signal_variance = Some(previous.signal_variance());
        fit_options.noise = Some(previous.noise());
        if options.kernel == GaussianKernel::RationalQuadratic
            && previous.kernel() == GaussianKernel::RationalQuadratic
        {
            fit_options.rational_quadratic_alpha = previous.rational_quadratic_alpha();
        }
    }
    GaussianProcess::fit(points, values, &fit_options)
}

/// Fit one model per inequality column and one per equality column, with the objective window.
type ConstraintModels = (Vec<Rc<dyn SurrogateModel>>, Vec<Rc<dyn SurrogateModel>>);

/// Return the constraint models of the current observations.
///
/// Surrogate constraints fit the inequality and the equality columns (`fit_equalities` true);
/// modeled feasibility fits the inequality columns only. Each fit uses the training policy of the
/// objective model, including the window and the warm start, and counts as one model fit. Predicted
/// means or probabilities guide only the acquisition search; actual residuals decide feasibility.
fn constraint_models(
    points: &Array2<f64>,
    constraints: &[ConstraintResiduals],
    options: &BayesianOptions,
    trainer: &mut Option<&mut ModelTrainer<'_>>,
    fits: &mut ModelFits,
    fit_equalities: bool,
) -> Result<ConstraintModels> {
    let first = &constraints[0];
    let mut fit_columns = |width: usize,
                           column: &dyn Fn(&ConstraintResiduals, usize) -> f64,
                           response: &dyn Fn(usize) -> BayesianResponse|
     -> Result<Vec<Rc<dyn SurrogateModel>>> {
        (0..width)
            .map(|index| {
                let values =
                    Array1::from_iter(constraints.iter().map(|record| column(record, index)));
                Ok(train_model(
                    points.view(),
                    values.view(),
                    options,
                    trainer,
                    fits,
                    response(index),
                )?
                .0)
            })
            .collect()
    };
    let inequality = fit_columns(
        first.inequality.len(),
        &|record, index| record.inequality[index],
        &BayesianResponse::Inequality,
    )?;
    let equality = if fit_equalities {
        fit_columns(
            first.equality.len(),
            &|record, index| record.equality[index],
            &BayesianResponse::Equality,
        )?
    } else {
        Vec::new()
    };
    Ok((inequality, equality))
}

/// Return the predicted response means of constraint models at one design.
///
/// Errors: a model error, or `Evaluation` when a prediction does not hold one value.
fn predicted_means(
    models: &[Rc<dyn SurrogateModel>],
    point: ArrayView1<'_, f64>,
) -> Result<Array1<f64>> {
    models
        .iter()
        .map(|model| {
            let prediction =
                model.predict(point.insert_axis(Axis(0)), UncertaintyKind::Response)?;
            if prediction.mean().len() != 1 {
                return evaluation_error(
                    "surrogate model prediction must hold one value per query row",
                );
            }
            Ok(prediction.mean()[0])
        })
        .collect()
}

/// Return the acquisition score of one design.
///
/// The built-in acquisitions borrow the model; a custom acquisition receives the shared handle.
/// Errors: the acquisition error, or `Evaluation` when it does not return exactly one value.
fn single_score(
    acquisition: &mut AcquisitionFunction<'_>,
    point: ArrayView1<'_, f64>,
    model: &Rc<dyn SurrogateModel>,
    current_best: f64,
    exploration: f64,
) -> Result<f64> {
    let points = point.insert_axis(Axis(0));
    let scores = match acquisition {
        AcquisitionFunction::ExpectedImprovement => {
            expected_improvement(points, model.as_ref(), current_best, exploration)?
        }
        AcquisitionFunction::ProbabilityOfImprovement => {
            probability_of_improvement(points, model.as_ref(), current_best, exploration)?
        }
        AcquisitionFunction::Custom(callback) => {
            (**callback)(points, model, current_best, exploration)?
        }
    };
    if scores.len() != 1 {
        return evaluation_error("acquisition_function must contain one scalar value");
    }
    Ok(scores[0])
}

/// Return the candidates to evaluate: the best-scored rows that are new.
///
/// The candidates are sorted by score, descending and stable. Unless repeats are allowed, a
/// candidate equal to an observation or to an earlier selected candidate (exact coordinate
/// equality) is skipped. The first `evaluate_from_batch` rows are returned; zero rows mean that no
/// new candidate exists.
fn select_candidates(
    candidates: &Array2<f64>,
    improvements: &Array1<f64>,
    observations: &Array2<f64>,
    options: &BayesianOptions,
) -> Array2<f64> {
    let mut order: Vec<usize> = (0..improvements.len()).collect();
    order.sort_by(|&left, &right| {
        improvements[right]
            .partial_cmp(&improvements[left])
            .expect("scores are finite")
    });
    let mut selected: Vec<usize> = Vec::new();
    for index in order {
        let candidate = candidates.row(index);
        if !options.allow_repeated_evaluations {
            let known = observations.rows().into_iter().any(|row| row == candidate);
            let repeated = selected
                .iter()
                .any(|&chosen| candidates.row(chosen) == candidate);
            if known || repeated {
                continue;
            }
        }
        selected.push(index);
        if selected.len() == options.evaluate_from_batch {
            break;
        }
    }
    candidates.select(Axis(0), &selected)
}

/// Call the optional stop callback with a completed record and return its stop request.
fn request_stop(
    stop_callback: &mut Option<&mut BayesianStopCallback<'_>>,
    record: &BayesianIteration,
) -> bool {
    stop_callback
        .as_deref_mut()
        .is_some_and(|callback| callback(record))
}

/// Keep the first, the stride-aligned, and the latest records, then apply the optional cap.
fn retain_record(
    history: &mut VecDeque<BayesianIteration>,
    record: BayesianIteration,
    options: &BayesianOptions,
) {
    if history.back().is_some_and(|last| {
        last.iteration != 1 && !last.iteration.is_multiple_of(options.history_stride)
    }) {
        history.pop_back();
    }
    history.push_back(record);
    if let Some(limit) = options.history_limit {
        while history.len() > limit {
            history.pop_front();
        }
    }
}

/// Return the result message of a status. `budget_message` describes the denied batch.
fn status_message(status: OptimizationStatus, budget_message: &str) -> String {
    match status {
        OptimizationStatus::ObjectiveThreshold => "Objective threshold reached.".into(),
        OptimizationStatus::Stopped => "Stopped by callback.".into(),
        OptimizationStatus::NoFeasibleStep => "Acquisition returned no unevaluated design.".into(),
        OptimizationStatus::MaxIterations => "Maximum iterations reached.".into(),
        OptimizationStatus::FinalFeasibilityFailed => "The fresh final observation violates the \
                                                       constraints, so it withdraws the earlier \
                                                       objective-threshold success."
            .into(),
        OptimizationStatus::FinalObjectiveThresholdFailed => "The fresh final objective is above \
                                                              the threshold, so it withdraws the \
                                                              earlier objective-threshold success."
            .into(),
        OptimizationStatus::MaxModelFits => "The model-fit budget denied a model fit.".into(),
        OptimizationStatus::MaxAcquisitionRows => {
            "The acquisition-row budget denied an acquisition request.".into()
        }
        _ => budget_message.into(),
    }
}

/// Return the budget-stop result of a run whose initial observation batch was denied.
///
/// No observation exists, so no incumbent, model, or feasibility evidence exists either. The
/// result holds the first planned design, `objective_value: None`, no observation,
/// `selected_observation_index: None`, `feasible: None`, and status `MaxEvaluations`.
fn denied_initial_result(
    problem: &PopulationProblem<'_, '_>,
    planned: &Array2<f64>,
    run: &RunBudget,
    options: &BayesianOptions,
    message: String,
    initial_rng_state: Option<ChaCha8Rng>,
    started: Instant,
) -> BayesianOptimizationResult {
    let dimension = problem.bounds.dimension();
    BayesianOptimizationResult {
        point: planned.row(0).to_owned(),
        objective_value: None,
        initial_point: planned.row(0).to_owned(),
        initial_objective_value: None,
        status: OptimizationStatus::MaxEvaluations,
        solver_status: OptimizationStatus::MaxEvaluations,
        success: false,
        useful_completion: false,
        feasible: None,
        constraint_violation: None,
        message,
        n_iterations: 0,
        counts: run.ledger.counts(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: Vec::new(),
        evaluated_points: Array2::zeros((0, dimension)),
        evaluated_objectives: Array1::zeros(0),
        evaluated_constraints: Vec::new(),
        constraint_tolerances: source_tolerances(problem),
        selected_observation_index: None,
        surrogate: None,
        initial_surrogate: None,
        initial_points: None,
        objective_threshold: options.objective_threshold,
        constraint_tolerance: options.constraint_tolerance,
        training_sample_count: None,
        final_reevaluated: None,
        initial_rng_state,
        model_fits: 0,
        acquisition_rows: 0,
    }
}
