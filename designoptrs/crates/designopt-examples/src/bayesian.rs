//! Bayesian point optimization with actual observation identity and independent work accounting.
//!
//! A training window changes model inputs only. All observations still define selection and novelty.
//! A requested fresh final observation can confirm or withdraw threshold success without refitting retained models.
//!
//! `designopt_point::bayesian` provides the general option surface: sampler, acquisition choice and optimizer,
//! exploration schedule, equality and direct constraints, and kernel and basis families.
//! This study examines expected feasible improvement with modeled feasibility.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use designopt_point::accounting::{EvaluationLedger, EvaluationReservation};
use designopt_point::{EvaluationBudget, EvaluationCounts};
use designopt_surrogate::{
    AcquisitionOptimizationResult, AcquisitionOptimizerOptions, GaussianBasis, GaussianKernel,
    GaussianProcessFitDiagnostics, GaussianProcessOptions, GaussianProcessSurrogate,
    OptimizationDirection, Prediction, PredictionModel, TrainableModel, UncertaintyKind,
    expected_improvement, normal_cdf, optimize_acquisition,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::Rng;
use std::{fmt, rc::Rc, time::Instant};

/// Control finite-box initialization, acquisition, fitting, retention, and final evidence.
#[derive(Debug, Clone)]
pub struct BayesianPointOptions {
    /// Maximum completed acquisition rounds. Zero keeps initial observations and requested output work.
    pub maximum_rounds: usize,
    /// Positive initial row count before repeat removal. Uniform box samples fill missing rows.
    pub initial_evaluations: usize,
    /// Expensive callback-row cap, including initial and requested fresh final observations.
    pub physical_row_budget: usize,
    /// Optional clone-shared enclosing callback ledger. None starts an independent unlimited ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Maximum calls to model fitting. Likelihood and family-selection work remain in model diagnostics.
    pub fit_budget: usize,
    /// Maximum acquisition prediction rows, each predicting all combined response channels.
    pub acquisition_row_budget: usize,
    /// Positive starts per acquisition round. The target default is 100.
    pub acquisition_starts: usize,
    /// Positive selected rows per complete expensive batch, at most acquisition_starts.
    pub evaluate_from_batch: usize,
    /// Native bounded coordinate-search controls. An explicit predictor cap can shorten this search.
    pub acquisition: AcquisitionOptimizerOptions,
    /// Gaussian-process controls. The point default fixes squared-exponential covariance and a constant mean family.
    pub model: GaussianProcessOptions,
    /// Start the hyperparameter search of each refit at the values of the previous fit. Default false.
    ///
    /// The option applies to the built-in Gaussian-process fit only; a custom `model_trainer` is unchanged.
    /// It has no effect when `model.optimize_hyperparameters` is false, because fixed settings need no start.
    /// Each response output keeps its own fitted length scales, signal deviation, and noise deviation.
    /// A warm-started refit therefore fits the outputs one at a time and reads them as one predictor.
    /// Each output is fitted independently in both forms, so the predictor form does not change.
    /// The length scales belong to the standardized coordinates of the previous fit. The refit
    /// standardizes with all current rows, so the start is near, not at, the previous optimum.
    /// Tradeoff: a warm start usually needs fewer likelihood evaluations. But the search can then
    /// stay near the previous optimum, while a start from the data-based values can reach another
    /// local optimum. Models, acquisitions, selected designs, and work counts can change.
    pub warm_start_hyperparameters: bool,
    /// Latent uncertainty is the default. Response uncertainty explicitly includes observation noise.
    pub uncertainty_kind: UncertaintyKind,
    /// Finite nonnegative inequality allowance in original residual units.
    pub inequality_tolerance: f64,
    /// Initial finite nonnegative required improvement. Each later acquisition round halves it.
    pub exploration: f64,
    /// Negative infinity disables stopping. Positive infinity accepts any finite feasible observation.
    pub objective_threshold: f64,
    /// Permit repeat evaluations for noisy callbacks. False removes initial repeats and excludes known candidates.
    pub allow_repeated_evaluations: bool,
    /// Fit only the newest positive number of observations. None uses all observations.
    /// A smaller window reduces fitting work and can change model quality; it does not restrict selection or novelty.
    pub max_training_samples: Option<usize>,
    /// Retain current initial, per-round, and final models. False fits only before acquisition needs a model.
    pub retain_surrogates: bool,
    /// Retain sampled starts and refined designs in round records.
    pub retain_trial_points: bool,
    /// Obtain a fresh complete observation of the selected design after the loop, without refitting the model.
    pub reevaluate_final_candidate: bool,
    /// Keep completed-round records independently from callbacks and actual work counts.
    pub retain_history: bool,
    pub history_stride: usize,
    /// Zero discards retained records, while callbacks and completed counts remain available.
    pub history_limit: Option<usize>,
}

impl Default for BayesianPointOptions {
    /// Use ten initial rows, thirty rounds, one evaluation from one hundred refined starts, and cold-started fits.
    fn default() -> Self {
        Self {
            maximum_rounds: 30,
            initial_evaluations: 10,
            physical_row_budget: usize::MAX,
            evaluation_ledger: None,
            fit_budget: usize::MAX,
            acquisition_row_budget: usize::MAX,
            acquisition_starts: 100,
            evaluate_from_batch: 1,
            acquisition: AcquisitionOptimizerOptions::default(),
            model: GaussianProcessOptions {
                kernel: GaussianKernel::SquaredExponential,
                basis: GaussianBasis::Constant,
                kernel_candidates: None,
                basis_candidates: None,
                ..Default::default()
            },
            warm_start_hyperparameters: false,
            uncertainty_kind: UncertaintyKind::Latent,
            inequality_tolerance: 0.0,
            exploration: 0.2,
            objective_threshold: f64::NEG_INFINITY,
            allow_repeated_evaluations: false,
            max_training_samples: None,
            retain_surrogates: true,
            retain_trial_points: true,
            reevaluate_final_candidate: false,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

/// Explain ordinary termination. None of these signals certifies a local or global optimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayesianStop {
    RoundLimit,
    PhysicalBudget,
    FitBudget,
    AcquisitionBudget,
    NoNovelDesigns,
    ObjectiveThreshold,
    Stopped,
    FinalObjectiveThresholdFailed,
    FinalFeasibilityFailed,
}

/// One actual finite combined callback response and its own physical residual verdict.
#[derive(Debug, Clone)]
pub struct BayesianObservation {
    pub point: Array1<f64>,
    pub objective: f64,
    pub inequalities: Array1<f64>,
    pub feasible: bool,
}

/// Acquisition purpose. Actual feasible evidence enables expected feasible improvement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayesianAcquisition {
    SeekFeasibility,
    ExpectedFeasibleImprovement,
}

/// One completed acquisition round, including a round with no new physical observation.
#[derive(Clone)]
pub struct BayesianIteration {
    pub iteration: usize,
    /// Selected actual observation after this round. Empty rounds keep an earlier observed index.
    pub observation: usize,
    /// Actual newly observed row indices. Empty means acquisition work completed without physical work.
    pub evaluated_observations: Vec<usize>,
    pub prior_feasible_incumbent: Option<usize>,
    pub acquisition_kind: BayesianAcquisition,
    pub exploration: f64,
    pub trial_points: Option<Array2<f64>>,
    pub search: AcquisitionOptimizationResult,
    pub previous_surrogate: Option<Rc<dyn PredictionModel>>,
    pub surrogate: Option<Rc<dyn PredictionModel>>,
    pub training_sample_count: Option<usize>,
    pub elapsed_seconds: f64,
}

impl fmt::Debug for BayesianIteration {
    /// Format numerical evidence without imposing Debug on structural prediction models.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BayesianIteration")
            .field("iteration", &self.iteration)
            .field("observation", &self.observation)
            .field("evaluated_observations", &self.evaluated_observations)
            .field("search", &self.search)
            .field("training_sample_count", &self.training_sample_count)
            .finish()
    }
}

/// Actual observations, accepted observation identity, separate work counts, and optional model snapshots.
#[derive(Clone)]
pub struct BayesianPointResult {
    pub observations: Vec<BayesianObservation>,
    pub initial_points: Array2<f64>,
    /// Best feasible observation anywhere in the ledger. Fresh final work does not erase historical evidence.
    pub best_feasible: Option<usize>,
    /// Observation supplying the returned scalar and design. A fresh final observation replaces this index.
    pub selected_observation: Option<usize>,
    pub physical_rows: usize,
    pub counts: EvaluationCounts,
    pub model_fits: usize,
    pub likelihood_evaluations: usize,
    pub fitting_fallbacks: usize,
    pub acquisition_rows: usize,
    pub acquisition_searches: usize,
    pub n_iterations: usize,
    pub termination: BayesianStop,
    pub solver_status: BayesianStop,
    pub success: bool,
    pub useful_completion: bool,
    /// None means a required initial or final observation was unavailable.
    pub feasible: Option<bool>,
    pub final_reevaluated: Option<bool>,
    pub surrogate: Option<Rc<dyn PredictionModel>>,
    pub initial_surrogate: Option<Rc<dyn PredictionModel>>,
    pub training_sample_count: Option<usize>,
    pub history: Option<Vec<BayesianIteration>>,
    pub fit_diagnostics: Option<Vec<GaussianProcessFitDiagnostics>>,
    pub elapsed_seconds: f64,
}

impl fmt::Debug for BayesianPointResult {
    /// Format observations and actual counters without requiring custom predictors to implement Debug.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BayesianPointResult")
            .field("observations", &self.observations)
            .field("selected_observation", &self.selected_observation)
            .field("termination", &self.termination)
            .field("counts", &self.counts)
            .field("model_fits", &self.model_fits)
            .finish()
    }
}

impl BayesianPointResult {
    /// Return the selected actual observation, including fresh evidence that withdraws an earlier success.
    pub fn incumbent(&self) -> Option<&BayesianObservation> {
        self.selected_observation
            .map(|index| &self.observations[index])
    }
}

/// Fit any structural predictor from finite aligned design and combined-response rows.
/// Return the same response width. Captured closure state supplies options; no thread-safety bound is required.
pub type BayesianPointModelTrainer<'a> = dyn FnMut(
        ArrayView2<'_, f64>,
        ArrayView2<'_, f64>,
        &GaussianProcessOptions,
    ) -> Result<Rc<dyn PredictionModel>>
    + 'a;

/// Observe a completed acquisition round and return true to stop, including for an empty evaluation round.
pub type BayesianPointProgressCallback<'a> = dyn FnMut(&BayesianIteration) -> bool + 'a;

/// Replace model training or observe completed rounds without changing physical observation admission.
#[derive(Default)]
pub struct BayesianPointCallbacks<'a> {
    pub model_trainer: Option<&'a mut BayesianPointModelTrainer<'a>>,
    pub progress: Option<&'a mut BayesianPointProgressCallback<'a>>,
}

/// Minimize a finite expensive scalar while observing a fixed number of finite inequality residuals.
///
/// The callback receives finite bounded design rows and returns objective-first rows of width 1+inequality_count.
/// Supply zero or more initial rows, at most `initial_evaluations`. Uniform box samples fill the
/// missing rows before admission; with zero rows, all `initial_evaluations` rows are sampled.
/// An empty initial design keeps the box width: its shape is `(0, bounds.dimension())`.
/// A design of another width, a row outside the box, and `initial_evaluations == 0` return
/// `InvalidInput` before any callback call.
/// Return actual observations, selected observation identity, truthful threshold/feasibility decisions, counts, and optional models/history.
/// Every expensive batch is atomic. Model windows affect fitting only. Selection and repeat exclusion use every observation.
/// Native coordinate searches can miss a better acquisition location. Gaussian feasibility products assume conditional output independence.
pub fn bayesian_point<F, R>(
    evaluate: F,
    bounds: &DesignBox,
    initial: ArrayView2<'_, f64>,
    inequality_count: usize,
    options: &BayesianPointOptions,
    rng: &mut R,
) -> Result<BayesianPointResult>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: Rng,
{
    bayesian_point_with_callbacks(
        evaluate,
        bounds,
        initial,
        inequality_count,
        options,
        rng,
        &mut BayesianPointCallbacks::default(),
    )
}

/// Run point Bayesian optimization with a structural trainer and a completed-round observer.
/// Inputs, numerical domains, outputs, assumptions, and limits follow bayesian_point. Callback errors remain errors.
pub fn bayesian_point_with_callbacks<F, R>(
    mut evaluate: F,
    bounds: &DesignBox,
    initial: ArrayView2<'_, f64>,
    inequality_count: usize,
    options: &BayesianPointOptions,
    rng: &mut R,
    callbacks: &mut BayesianPointCallbacks<'_>,
) -> Result<BayesianPointResult>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: Rng,
{
    validate_options(bounds, initial, options)?;
    let width = inequality_count
        .checked_add(1)
        .ok_or_else(|| DesignOptError::InvalidInput("Bayesian response width overflowed".into()))?;
    let started = Instant::now();
    let ledger = options
        .evaluation_ledger
        .clone()
        .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default()));
    let mut planned: Vec<Array1<f64>> = initial
        .rows()
        .into_iter()
        .map(|row| row.to_owned())
        .collect();
    planned.extend(
        sample_box(bounds, options.initial_evaluations - initial.nrows(), rng)?
            .rows()
            .into_iter()
            .map(|row| row.to_owned()),
    );
    if !options.allow_repeated_evaluations {
        planned.sort_by(|left, right| {
            left.iter()
                .zip(right)
                .find_map(|(left, right)| {
                    let order = left.partial_cmp(right).expect("initial rows are finite");
                    (!order.is_eq()).then_some(order)
                })
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        planned.dedup_by(|left, right| left == right);
    }
    let initial_points =
        Array2::from_shape_fn((planned.len(), bounds.dimension()), |(row, column)| {
            planned[row][column]
        });
    let mut result = BayesianPointResult {
        observations: Vec::new(),
        initial_points: initial_points.clone(),
        best_feasible: None,
        selected_observation: None,
        physical_rows: 0,
        counts: ledger.counts(),
        model_fits: 0,
        likelihood_evaluations: 0,
        fitting_fallbacks: 0,
        acquisition_rows: 0,
        acquisition_searches: 0,
        n_iterations: 0,
        termination: BayesianStop::RoundLimit,
        solver_status: BayesianStop::RoundLimit,
        success: false,
        useful_completion: false,
        feasible: None,
        final_reevaluated: None,
        surrogate: None,
        initial_surrogate: None,
        training_sample_count: None,
        history: options.retain_history.then(Vec::new),
        fit_diagnostics: options.retain_history.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    // Step 1: Admit and observe the complete initial batch before invoking the combined response callback.
    let Some(mut reservation) = reserve_physical(&ledger, initial_points.nrows(), &result, options)
    else {
        result.termination = BayesianStop::PhysicalBudget;
        result.solver_status = result.termination;
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    observe(
        &mut evaluate,
        initial_points.view(),
        width,
        options.inequality_tolerance,
        &ledger,
        &mut reservation,
        &mut result,
    )?;
    result.selected_observation = selected_observation(&result.observations, result.best_feasible);
    let mut model: Option<Rc<dyn PredictionModel>> = None;
    let mut model_current = false;
    // Fitted hyperparameters of the previous built-in fit. They stay None without warm starts.
    let mut warm_starts = None;
    if options.retain_surrogates {
        model = fit_model(
            &mut result,
            bounds.dimension(),
            width,
            options,
            &mut callbacks.model_trainer,
            &mut warm_starts,
        )?;
        model_current = model.is_some();
        result.initial_surrogate = model.clone();
        if model.is_none() {
            result.termination = BayesianStop::FitBudget;
        }
    }
    // Step 2: Refine starts, select eligible designs, and observe each complete candidate batch.
    if result.termination != BayesianStop::FitBudget {
        for iteration in 1..=options.maximum_rounds {
            if threshold_reached(&result, options.objective_threshold) {
                result.termination = BayesianStop::ObjectiveThreshold;
                break;
            }
            let remaining = options
                .acquisition_row_budget
                .saturating_sub(result.acquisition_rows);
            if remaining == 0 {
                result.termination = BayesianStop::AcquisitionBudget;
                break;
            }
            if !model_current {
                model = fit_model(
                    &mut result,
                    bounds.dimension(),
                    width,
                    options,
                    &mut callbacks.model_trainer,
                    &mut warm_starts,
                )?;
                model_current = model.is_some();
                if !model_current {
                    result.termination = BayesianStop::FitBudget;
                    break;
                }
            }
            let prior_model = model.as_ref().expect("current acquisition model").clone();
            let prior_incumbent = result.best_feasible;
            let kind = if prior_incumbent.is_some() {
                BayesianAcquisition::ExpectedFeasibleImprovement
            } else {
                BayesianAcquisition::SeekFeasibility
            };
            let exploration = options.exploration * 0.5_f64.powf((iteration - 1) as f64);
            let starts = sample_box(bounds, options.acquisition_starts.min(remaining), rng)?;
            let free = bounds
                .lengths()
                .iter()
                .filter(|width| **width > 0.0)
                .count();
            let per_iteration = 2usize
                .checked_mul(free)
                .and_then(|value| value.checked_mul(starts.nrows()))
                .ok_or_else(|| {
                    DesignOptError::InvalidInput("acquisition preflight overflowed".into())
                })?;
            let mut search_options = options.acquisition.clone();
            if let Some(allowed) = (remaining - starts.nrows()).checked_div(per_iteration) {
                search_options.maximum_iterations = search_options.maximum_iterations.min(allowed);
            }
            search_options.retain_history = options.retain_history && options.retain_trial_points;
            let incumbent_value = prior_incumbent.map(|index| result.observations[index].objective);
            let mut predictor_rows = 0;
            result.acquisition_searches += 1;
            let mut search = optimize_acquisition(
                |queries| {
                    if queries.nrows() > remaining.saturating_sub(predictor_rows) {
                        return Err(DesignOptError::Numerical(
                            "acquisition exceeded its preflight row allowance".into(),
                        ));
                    }
                    predictor_rows += queries.nrows();
                    let prediction = match options.uncertainty_kind {
                        UncertaintyKind::Latent => prior_model.predict_latent(queries)?,
                        UncertaintyKind::Response => prior_model.predict(queries)?,
                    };
                    if prediction.mean.dim() != (queries.nrows(), width) {
                        return Err(DesignOptError::Evaluation(
                            "model prediction width must match combined training responses".into(),
                        ));
                    }
                    let probability =
                        modeled_feasibility(&prediction, options.inequality_tolerance)?;
                    if let Some(best) = incumbent_value {
                        Ok(expected_improvement(
                            &prediction,
                            0,
                            best,
                            exploration,
                            OptimizationDirection::Minimize,
                        )? * probability)
                    } else {
                        Ok(probability)
                    }
                },
                bounds,
                starts.view(),
                &search_options,
            )?;
            result.acquisition_rows += predictor_rows;
            let mut order: Vec<usize> = (0..search.designs.nrows()).collect();
            order.sort_by(|&left, &right| {
                search.acquisition[right].total_cmp(&search.acquisition[left])
            });
            let mut selected: Vec<usize> = Vec::new();
            for row in order {
                if !options.allow_repeated_evaluations
                    && (result
                        .observations
                        .iter()
                        .any(|observed| observed.point.view() == search.designs.row(row))
                        || selected
                            .iter()
                            .any(|&old| search.designs.row(old) == search.designs.row(row)))
                {
                    continue;
                }
                selected.push(row);
                if selected.len() == options.evaluate_from_batch {
                    break;
                }
            }
            let offset = result.observations.len();
            if !selected.is_empty() {
                let designs = search.designs.select(ndarray::Axis(0), &selected);
                let Some(mut reservation) =
                    reserve_physical(&ledger, designs.nrows(), &result, options)
                else {
                    result.termination = BayesianStop::PhysicalBudget;
                    break;
                };
                observe(
                    &mut evaluate,
                    designs.view(),
                    width,
                    options.inequality_tolerance,
                    &ledger,
                    &mut reservation,
                    &mut result,
                )?;
                result.selected_observation =
                    selected_observation(&result.observations, result.best_feasible);
                model_current = false;
                if options.retain_surrogates {
                    model = fit_model(
                        &mut result,
                        bounds.dimension(),
                        width,
                        options,
                        &mut callbacks.model_trainer,
                        &mut warm_starts,
                    )?;
                    model_current = model.is_some();
                    if !model_current {
                        result.termination = BayesianStop::FitBudget;
                    }
                }
            }
            result.n_iterations = iteration;
            let trial_points = options.retain_trial_points.then_some(starts);
            if !options.retain_trial_points {
                search.designs = Array2::zeros((0, bounds.dimension()));
                search.objective_history = None;
            }
            let record = BayesianIteration {
                iteration,
                observation: result
                    .selected_observation
                    .expect("initial observation exists"),
                evaluated_observations: (offset..result.observations.len()).collect(),
                prior_feasible_incumbent: prior_incumbent,
                acquisition_kind: kind,
                exploration,
                trial_points,
                search,
                previous_surrogate: options.retain_surrogates.then_some(prior_model),
                surrogate: if options.retain_surrogates {
                    model.clone()
                } else {
                    None
                },
                training_sample_count: if options.retain_surrogates {
                    result.training_sample_count
                } else {
                    None
                },
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            let stopped = callbacks
                .progress
                .as_mut()
                .is_some_and(|callback| callback(&record));
            retain_round(&mut result, record, options);
            if stopped {
                result.termination = BayesianStop::Stopped;
                break;
            }
            if selected.is_empty() {
                result.termination = BayesianStop::NoNovelDesigns;
                break;
            }
            if result.termination == BayesianStop::FitBudget {
                break;
            }
        }
    }
    if result.termination == BayesianStop::RoundLimit
        && threshold_reached(&result, options.objective_threshold)
    {
        result.termination = BayesianStop::ObjectiveThreshold;
    }
    result.surrogate = if options.retain_surrogates && model_current {
        model
    } else {
        None
    };
    result.solver_status = result.termination;
    result.feasible = result.incumbent().map(|observed| observed.feasible);
    // Step 3: Fresh final evidence deliberately replaces the selected observation, even when it worsens the scalar.
    if options.reevaluate_final_candidate {
        let selected = result
            .incumbent()
            .expect("initial observation exists")
            .point
            .clone()
            .insert_axis(ndarray::Axis(0));
        if let Some(mut reservation) = reserve_physical(&ledger, 1, &result, options) {
            observe(
                &mut evaluate,
                selected.view(),
                width,
                options.inequality_tolerance,
                &ledger,
                &mut reservation,
                &mut result,
            )?;
            result.selected_observation = Some(result.observations.len() - 1);
            result.final_reevaluated = Some(true);
            result.feasible = result.incumbent().map(|observation| observation.feasible);
            let reached = threshold_reached(&result, options.objective_threshold);
            if result.solver_status == BayesianStop::ObjectiveThreshold
                && result.feasible == Some(false)
            {
                result.termination = BayesianStop::FinalFeasibilityFailed;
            } else if result.solver_status == BayesianStop::ObjectiveThreshold && !reached {
                result.termination = BayesianStop::FinalObjectiveThresholdFailed;
            } else if reached && result.solver_status != BayesianStop::Stopped {
                result.termination = BayesianStop::ObjectiveThreshold;
            }
            result.solver_status = result.termination;
        } else {
            result.final_reevaluated = Some(false);
            result.feasible = None;
            result.termination = BayesianStop::PhysicalBudget;
        }
    }
    if ledger.exhausted() {
        result.termination = BayesianStop::PhysicalBudget;
    }
    result.counts = ledger.counts();
    result.success =
        result.termination == BayesianStop::ObjectiveThreshold && result.feasible == Some(true);
    result.useful_completion = result.feasible == Some(true)
        && matches!(
            result.termination,
            BayesianStop::ObjectiveThreshold
                | BayesianStop::RoundLimit
                | BayesianStop::NoNovelDesigns
                | BayesianStop::FinalObjectiveThresholdFailed
        );
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Validate zero or more finite bounded initial rows and positive search controls before any model callback.
/// A positive `initial_evaluations` gives at least one planned initial row, also when repeats are removed.
/// An admitted initial batch then yields the observation that the acquisition loop needs.
fn validate_options(
    bounds: &DesignBox,
    initial: ArrayView2<'_, f64>,
    options: &BayesianPointOptions,
) -> Result<()> {
    if options.initial_evaluations == 0
        || initial.nrows() > options.initial_evaluations
        || initial.ncols() != bounds.dimension()
        || initial.iter().any(|value| !value.is_finite())
        || !bounds.contains(initial)?.iter().all(|value| *value)
        || bounds.lengths().iter().any(|width| !width.is_finite())
        || options.acquisition_starts == 0
        || options.evaluate_from_batch == 0
        || options.evaluate_from_batch > options.acquisition_starts
        || options.max_training_samples == Some(0)
        || options.history_stride == 0
        || !options.acquisition.initial_step.is_finite()
        || options.acquisition.initial_step <= 0.0
        || options.acquisition.initial_step > 1.0
        || !options.acquisition.step_tolerance.is_finite()
        || options.acquisition.step_tolerance <= 0.0
        || !options.inequality_tolerance.is_finite()
        || options.inequality_tolerance < 0.0
        || !options.exploration.is_finite()
        || options.exploration < 0.0
        || options.objective_threshold.is_nan()
    {
        return Err(DesignOptError::InvalidInput("Bayesian point controls require finite bounded initial rows, valid counts, and finite nonnegative tolerances".into()));
    }
    Ok(())
}

/// Admit a complete combined-response batch. Residual output columns do not fabricate constraint callback rows.
fn reserve_physical(
    ledger: &EvaluationLedger,
    count: usize,
    result: &BayesianPointResult,
    options: &BayesianPointOptions,
) -> Option<EvaluationReservation> {
    if count
        > options
            .physical_row_budget
            .saturating_sub(result.physical_rows)
    {
        return None;
    }
    ledger.reserve(count, 0).ok()
}

/// Observe an admitted finite combined-response batch and retain each row's own residual verdict.
/// Callback failures and wrong/nonfinite outputs remain errors. Invoked rows and batches remain counted.
#[allow(clippy::too_many_arguments)]
fn observe<F>(
    evaluate: &mut F,
    samples: ArrayView2<'_, f64>,
    width: usize,
    tolerance: f64,
    ledger: &EvaluationLedger,
    reservation: &mut EvaluationReservation,
    result: &mut BayesianPointResult,
) -> Result<()>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
{
    reservation.begin_objective(samples.nrows())?;
    result.physical_rows += samples.nrows();
    result.counts = ledger.counts();
    let responses = evaluate(samples)?;
    if responses.dim() != (samples.nrows(), width)
        || responses.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::Evaluation("Bayesian response rows require finite objective and declared finite inequality residuals".into()));
    }
    for (point, response) in samples.rows().into_iter().zip(responses.rows()) {
        let inequalities = Array1::from_iter(response.iter().skip(1).copied());
        let feasible = inequalities.iter().all(|residual| *residual <= tolerance);
        let index = result.observations.len();
        if feasible
            && result
                .best_feasible
                .is_none_or(|old| response[0] < result.observations[old].objective)
        {
            result.best_feasible = Some(index);
        }
        result.observations.push(BayesianObservation {
            point: point.to_owned(),
            objective: response[0],
            inequalities,
            feasible,
        });
    }
    result.counts = ledger.counts();
    Ok(())
}

/// Fitted hyperparameters of one response output. A warm-started refit starts its search here.
#[derive(Debug, Clone)]
struct OutputStart {
    /// Length scales in the standardized fitting coordinates of the fit that produced them.
    length_scales: Vec<f64>,
    /// Signal standard deviation in original response units. None for a custom covariance.
    signal_standard_deviation: Option<f64>,
    /// Noise standard deviation in original response units.
    noise_standard_deviation: f64,
}

/// Return the fitted hyperparameters of every output of `model`, in output order, or None before a fit.
fn output_starts(model: &GaussianProcessSurrogate) -> Option<Vec<OutputStart>> {
    let lengths = model.fitted_length_scales()?;
    let signals = model.fitted_signal_standard_deviation()?;
    let noises = model.fitted_noise_standard_deviation()?;
    Some(
        (0..lengths.nrows())
            .map(|output| OutputStart {
                length_scales: lengths.row(output).to_vec(),
                signal_standard_deviation: signals[output],
                noise_standard_deviation: noises[output],
            })
            .collect(),
    )
}

/// Independently fitted single-output Gaussian processes, one per response column, read as one predictor.
/// The joint Gaussian-process fit also fits each output independently. This form exists only
/// because each output of a warm-started refit needs its own start values.
struct OutputColumns(Vec<GaussianProcessSurrogate>);

impl OutputColumns {
    /// Concatenate the one-column predictions of every output in column order.
    fn combine(
        &self,
        samples: ArrayView2<'_, f64>,
        predict: impl Fn(&GaussianProcessSurrogate, ArrayView2<'_, f64>) -> Result<Prediction>,
    ) -> Result<Prediction> {
        let parts = self
            .0
            .iter()
            .map(|model| predict(model, samples))
            .collect::<Result<Vec<_>>>()?;
        let mean = Array2::from_shape_fn((samples.nrows(), parts.len()), |(row, column)| {
            parts[column].mean[(row, 0)]
        });
        let deviation = parts
            .iter()
            .map(|part| part.standard_deviation.as_ref())
            .collect::<Option<Vec<_>>>()
            .map(|columns| {
                Array2::from_shape_fn((samples.nrows(), columns.len()), |(row, column)| {
                    columns[column][(row, 0)]
                })
            });
        Prediction::new(
            mean,
            deviation,
            parts.first().and_then(|part| part.uncertainty_kind),
        )
    }
}

impl PredictionModel for OutputColumns {
    /// Predict every output with its configured uncertainty kind.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.combine(samples, |model, rows| model.predict(rows))
    }

    /// Predict every output with latent uncertainty, without observation noise.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.combine(samples, |model, rows| model.predict_latent(rows))
    }
}

/// Add the work counts of one built-in fit to the result and keep its diagnostics when history is retained.
fn record_fit(result: &mut BayesianPointResult, diagnostics: &GaussianProcessFitDiagnostics) {
    for output in &diagnostics.outputs {
        result.likelihood_evaluations +=
            output.likelihood_evaluations + output.primary_likelihood_evaluations.unwrap_or(0);
        result.fitting_fallbacks += usize::from(output.used_fallback);
    }
    if let Some(history) = &mut result.fit_diagnostics {
        history.push(diagnostics.clone());
    }
}

/// Fit the newest configured window, retaining every observation for incumbent selection and novelty.
/// Return None when the independent fit-call cap denies a requested model. Custom trainers need only prediction behavior.
///
/// `warm_starts` holds the fitted hyperparameters of the previous built-in fit. With
/// `warm_start_hyperparameters` and optimized hyperparameters, a refit fits each output from its
/// previous values, and the function then replaces `warm_starts` with the new values.
/// Otherwise it stays None, and every fit is the joint cold-started fit.
fn fit_model(
    result: &mut BayesianPointResult,
    dimension: usize,
    width: usize,
    options: &BayesianPointOptions,
    trainer: &mut Option<&mut BayesianPointModelTrainer<'_>>,
    warm_starts: &mut Option<Vec<OutputStart>>,
) -> Result<Option<Rc<dyn PredictionModel>>> {
    if result.model_fits == options.fit_budget {
        result.training_sample_count = None;
        return Ok(None);
    }
    let count = options
        .max_training_samples
        .unwrap_or(result.observations.len())
        .min(result.observations.len());
    let offset = result.observations.len() - count;
    let samples = Array2::from_shape_fn((count, dimension), |(row, column)| {
        result.observations[offset + row].point[column]
    });
    let responses = Array2::from_shape_fn((count, width), |(row, column)| {
        let observation = &result.observations[offset + row];
        if column == 0 {
            observation.objective
        } else {
            observation.inequalities[column - 1]
        }
    });
    result.model_fits += 1;
    let model: Rc<dyn PredictionModel> = if let Some(callback) = trainer.as_mut() {
        callback(samples.view(), responses.view(), &options.model)?
    } else if let Some(starts) = warm_starts.as_ref().filter(|starts| starts.len() == width) {
        // Warm start: fit each output alone, from the hyperparameters of its previous fit.
        let mut outputs = Vec::with_capacity(width);
        let mut combined = GaussianProcessFitDiagnostics {
            accepted_rows: 0,
            discarded_rows: 0,
            outputs: Vec::with_capacity(width),
            elapsed_seconds: 0.0,
        };
        for (column, start) in starts.iter().enumerate() {
            let mut model_options = options.model.clone();
            model_options.length_scales = start.length_scales.clone();
            model_options.signal_standard_deviation = start.signal_standard_deviation;
            model_options.noise_standard_deviation = Some(start.noise_standard_deviation);
            let mut model = GaussianProcessSurrogate::new(model_options);
            model.fit(
                samples.view(),
                responses.column(column).insert_axis(Axis(1)),
            )?;
            if let Some(diagnostics) = &model.diagnostics {
                combined.accepted_rows = diagnostics.accepted_rows;
                combined.discarded_rows = diagnostics.discarded_rows;
                combined.outputs.extend(diagnostics.outputs.iter().cloned());
                combined.elapsed_seconds += diagnostics.elapsed_seconds;
            }
            outputs.push(model);
        }
        record_fit(result, &combined);
        *warm_starts = outputs
            .iter()
            .map(output_starts)
            .collect::<Option<Vec<_>>>()
            .map(|parts| parts.into_iter().flatten().collect());
        Rc::new(OutputColumns(outputs))
    } else {
        let mut model = GaussianProcessSurrogate::new(options.model.clone());
        model.fit(samples.view(), responses.view())?;
        if let Some(diagnostics) = &model.diagnostics {
            record_fit(result, diagnostics);
        }
        if options.warm_start_hyperparameters && options.model.optimize_hyperparameters {
            *warm_starts = output_starts(&model);
        }
        Rc::new(model)
    };
    result.training_sample_count = Some(count);
    Ok(Some(model))
}

/// Select the best actual feasible observation, or the lowest objective if no feasible row exists.
fn selected_observation(
    observations: &[BayesianObservation],
    feasible: Option<usize>,
) -> Option<usize> {
    feasible.or_else(|| {
        (0..observations.len()).min_by(|&left, &right| {
            observations[left]
                .objective
                .total_cmp(&observations[right].objective)
        })
    })
}

/// Check the selected observation's own finite scalar and residual verdict against an active threshold.
fn threshold_reached(result: &BayesianPointResult, threshold: f64) -> bool {
    threshold > f64::NEG_INFINITY
        && result
            .incumbent()
            .is_some_and(|observation| observation.feasible && observation.objective <= threshold)
}

/// Retain first, stride-selected, and latest completed rounds. A zero limit still preserves callbacks and work counts.
fn retain_round(
    result: &mut BayesianPointResult,
    record: BayesianIteration,
    options: &BayesianPointOptions,
) {
    if let Some(history) = &mut result.history {
        if history.last().is_some_and(|previous| {
            previous.iteration != 1 && previous.iteration % options.history_stride != 0
        }) {
            history.pop();
        }
        history.push(record);
        if let Some(limit) = options.history_limit {
            let excess = history.len().saturating_sub(limit);
            history.drain(..excess);
        }
    }
}

/// Multiply marginal Gaussian inequality-satisfaction probabilities under conditional output independence.
/// Use the supplied deviation convention consistently. These probabilities do not certify physical feasibility.
fn modeled_feasibility(prediction: &Prediction, tolerance: f64) -> Result<Array1<f64>> {
    let deviation = prediction.standard_deviation.as_ref().ok_or_else(|| {
        DesignOptError::Numerical(
            "Bayesian feasibility acquisition needs predictive deviations".into(),
        )
    })?;
    Ok(Array1::from_shape_fn(prediction.mean.nrows(), |row| {
        (1..prediction.mean.ncols())
            .map(|column| {
                if deviation[(row, column)] == 0.0 {
                    f64::from(prediction.mean[(row, column)] <= tolerance)
                } else {
                    normal_cdf(
                        (tolerance - prediction.mean[(row, column)]) / deviation[(row, column)],
                    )
                }
            })
            .product()
    }))
}
