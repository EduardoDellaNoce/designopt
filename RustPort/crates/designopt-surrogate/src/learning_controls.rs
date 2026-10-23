//! Configurable response-learning workflows with explicit initialization and pre-update snapshots.
//!
//! The original learning functions keep their defaults. This additive runner exposes source workflow choices.
//! Model callbacks own their captured settings. They need neither serialization nor thread-safe shared ownership.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::learning::{append_rows, initial_ledger, validate_designs, validate_learning_options};
use crate::protocol::validate_query;
use crate::{
    BoxSamplingFunction, CandidateRequest, CandidateSelection, CandidateStrategy,
    LearningRunOptions, LearningStopReason, LineSearchSamplingDiagnostics,
    LineSearchSamplingResult, OptimalSamplingDiagnostics, OptimalSamplingResult, Prediction,
    PredictionModel, RegionalSamplingDiagnostics, RegionalSamplingResult, SurrogateModel,
    TrainableModel, TrainingData, novel_rows, uniform_design_box_sampler,
};
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::RngCore;
use std::{cell::Cell, rc::Rc, time::Instant};

/// State retained before an expensive evaluation and model update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum LearningSnapshotMode {
    MetricsOnly,
    Parameters,
    Checkpoints,
    FullModels,
}

/// Positive one-based snapshot interval. Full-model mode requires cadence one and final retention.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningSnapshotPolicy {
    pub mode: LearningSnapshotMode,
    pub cadence: usize,
    pub retain_final: bool,
}

impl Default for LearningSnapshotPolicy {
    /// Retain metrics without copying model state.
    fn default() -> Self {
        Self {
            mode: LearningSnapshotMode::MetricsOnly,
            cadence: 1,
            retain_final: true,
        }
    }
}

/// A replacement fit creates a fresh model. An append update preserves model-specific update behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum LearningFitPolicy {
    FreshFit,
    AppendUpdate,
}

/// Apply the configured physical batch cap, or evaluate every novel proposal within the scientific budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum LearningBatchPolicy {
    ConfiguredBatch,
    AllProposals,
}

/// Additive workflow choices. `run` retains the established scientific budgets and thorough initialization defaults.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningWorkflowOptions {
    pub run: LearningRunOptions,
    pub fit_policy: LearningFitPolicy,
    pub batch_policy: LearningBatchPolicy,
    pub snapshot: LearningSnapshotPolicy,
    /// Keep or stream requested rounds that return no novel design. Required final checkpoints remain available independently.
    /// Skipped schedules never produce records.
    pub retain_empty_rounds: bool,
}

impl Default for LearningWorkflowOptions {
    /// Use fresh replacement fits, the configured batch cap, and metrics-only records.
    fn default() -> Self {
        Self {
            run: LearningRunOptions::default(),
            fit_policy: LearningFitPolicy::FreshFit,
            batch_policy: LearningBatchPolicy::ConfiguredBatch,
            snapshot: LearningSnapshotPolicy::default(),
            retain_empty_rounds: false,
        }
    }
}

impl LearningWorkflowOptions {
    /// Match source top-down updates: append all novel proposals and retain empty requested rounds.
    pub fn top_down() -> Self {
        Self {
            fit_policy: LearningFitPolicy::AppendUpdate,
            batch_policy: LearningBatchPolicy::AllProposals,
            retain_empty_rounds: true,
            ..Self::default()
        }
    }
}

/// Select one initialization route. Historical observations and fitted-model rows can lie outside proposal bounds.
pub enum LearningWorkflowInitialization<M> {
    /// Evaluate finite in-box designs after novelty and budget filtering.
    Designs(Array2<f64>),
    /// Fit supplied finite responses without spending the new physical-evaluation budget.
    Observations {
        samples: Array2<f64>,
        measures: Array2<f64>,
    },
    /// Reuse a fitted model and its retained finite training data without another fit or physical evaluation.
    Model(M),
    /// Try up to three sampled batches. Accept the first nonempty novel batch, including partial batches.
    Sample { region: Option<DesignBox> },
}

/// The model operation requested from a typed custom fitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum LearningFitOperation {
    Initial,
    Replace,
    Append,
}

/// Fit stage metadata. Active-learning iterations are one-based; initialization has no iteration number.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct LearningFitStage {
    pub operation: LearningFitOperation,
    pub iteration: Option<usize>,
}

/// A custom fitter can apply typed options or observation weights. Errors must preserve the model's last valid state.
pub trait LearningModelFitter<M> {
    /// Fit the supplied finite paired rows. Append stages receive only the new batch; other stages receive all rows.
    fn fit(
        &mut self,
        model: &mut M,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        stage: LearningFitStage,
    ) -> Result<()>;
}

impl<M, F> LearningModelFitter<M> for F
where
    F: FnMut(&mut M, ArrayView2<'_, f64>, ArrayView2<'_, f64>, LearningFitStage) -> Result<()>,
{
    /// Forward finite fit rows and operation metadata to the mutable collaborator.
    fn fit(
        &mut self,
        model: &mut M,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        stage: LearningFitStage,
    ) -> Result<()> {
        self(model, x, y, stage)
    }
}

/// Callback-created independent state. No snapshot is inferred from training arrays alone.
pub enum LearningWorkflowSnapshot<M, P> {
    Parameters(P),
    Model(Box<M>),
}

/// Native sampling evidence retained without changing the established `CandidateSelection` interface.
#[derive(Debug, Clone, serde::Serialize)]
pub enum LearningSamplingEvidence {
    TwoRay(Box<LineSearchSamplingDiagnostics>),
    RegionalPool(Box<RegionalSamplingDiagnostics>),
    Optimal(Box<OptimalSamplingDiagnostics>),
}

/// One request result, including aligned regional membership and optional complete native sampling diagnostics.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningWorkflowSelection {
    pub selection: CandidateSelection,
    pub is_in_requested_region: Option<Array1<bool>>,
    pub evidence: Option<LearningSamplingEvidence>,
}

impl From<CandidateSelection> for LearningWorkflowSelection {
    /// Wrap an existing strategy result without inventing regional labels or work evidence.
    fn from(selection: CandidateSelection) -> Self {
        Self {
            selection,
            is_in_requested_region: None,
            evidence: None,
        }
    }
}

impl From<LineSearchSamplingResult> for LearningWorkflowSelection {
    /// Move the complete ray result and diagnostics into a workflow request record.
    fn from(value: LineSearchSamplingResult) -> Self {
        Self {
            selection: value.selection,
            is_in_requested_region: value.is_in_requested_region,
            evidence: Some(LearningSamplingEvidence::TwoRay(Box::new(
                value.diagnostics,
            ))),
        }
    }
}

impl From<RegionalSamplingResult> for LearningWorkflowSelection {
    /// Move the complete regional-pool result into a workflow request record.
    fn from(value: RegionalSamplingResult) -> Self {
        Self {
            selection: value.selection,
            is_in_requested_region: value.is_in_requested_region,
            evidence: Some(LearningSamplingEvidence::RegionalPool(Box::new(
                value.diagnostics,
            ))),
        }
    }
}

impl From<OptimalSamplingResult> for LearningWorkflowSelection {
    /// Move the complete optimal-acquisition result into a workflow request record.
    fn from(value: OptimalSamplingResult) -> Self {
        Self {
            selection: value.selection,
            is_in_requested_region: value.is_in_requested_region,
            evidence: Some(LearningSamplingEvidence::Optimal(Box::new(
                value.diagnostics,
            ))),
        }
    }
}

/// A scheduled strategy can issue several requests with the same pre-round model, ledger, and acquisition state.
pub trait LearningWorkflowStrategy {
    type RoundState;
    /// Validate configured scheduling controls against the fitted positive response width before proposal rounds.
    fn validate(&self, _outputs: usize) -> Result<()> {
        Ok(())
    }
    /// Update typed acquisition state before a budget-permitted one-based iteration, including a skipped iteration.
    fn before_iteration(&mut self, _iteration: usize) -> Result<()> {
        Ok(())
    }
    /// Report a deterministic schedule. It must not depend on mutable acquisition state or consume random numbers.
    fn is_scheduled(&self, _iteration: usize, _outputs: usize) -> bool {
        true
    }
    /// Copy the current acquisition state into an owned round record. Shared mutable captures require explicit independent copies.
    fn snapshot_state(&self) -> Self::RoundState;
    /// Return finite in-box proposals and optional evidence. Every request sees the same pre-round ledger.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>>;
}

impl<S: CandidateStrategy + ?Sized> LearningWorkflowStrategy for S {
    type RoundState = ();
    /// Existing strategies have no separate mutable acquisition-state payload.
    fn snapshot_state(&self) {}
    /// Adapt one existing strategy call without changing its proposal behavior.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        _iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        Ok(vec![self.select(request, rng)?.into()])
    }
}

/// Actual prediction calls and rows through the immutable request-model view. These counts exclude physical evaluations and fitting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct LearningPredictionWork {
    pub calls: usize,
    pub rows: usize,
}

/// A requested round. Snapshots describe the model before this round's physical evaluation and update.
pub struct LearningWorkflowIteration<M, P, A> {
    pub iteration: usize,
    pub selections: Vec<LearningWorkflowSelection>,
    pub designs: Array2<f64>,
    pub measures: Array2<f64>,
    /// Missing scores remain `None`; they are not replaced with zero or a probability.
    pub acquisition: Vec<Option<f64>>,
    pub acquisition_state: A,
    pub snapshot: Option<LearningWorkflowSnapshot<M, P>>,
    /// Optional copies of retained finite data. These arrays do not represent a complete model checkpoint.
    pub training_samples_before_update: Option<Array2<f64>>,
    pub training_measures_before_update: Option<Array2<f64>>,
    pub prediction_work: LearningPredictionWork,
    pub skipped_repeated_rows: usize,
    pub repeated_evaluation_rows: usize,
    pub truncated_rows: usize,
    pub evaluated_rows: usize,
    pub model_fits: usize,
    pub elapsed_seconds: f64,
}

/// Optional mutable collaborators. Providers return owned independent snapshots; Rust cannot deep-copy arbitrary shared callback state.
/// Captures are not serialized or rolled back. Callback errors propagate; completed physical evaluations cannot be undone.
pub struct LearningWorkflowCallbacks<'a, M, P = (), A = ()> {
    pub initial_sampler: Option<&'a mut dyn BoxSamplingFunction>,
    pub fitter: Option<&'a mut dyn LearningModelFitter<M>>,
    pub parameter_snapshotter: Option<&'a mut LearningParameterSnapshotter<'a, M, P>>,
    pub model_snapshotter: Option<&'a mut LearningModelSnapshotter<'a, M>>,
    pub trace_sink: Option<&'a mut LearningWorkflowTraceSink<'a, M, P, A>>,
}

/// Create an owned independent parameter payload from the pre-update fitted model.
pub type LearningParameterSnapshotter<'a, M, P> = dyn FnMut(&M) -> Result<P> + 'a;
/// Create an independent complete model checkpoint. Models with shared mutable callbacks need a custom copying policy.
pub type LearningModelSnapshotter<'a, M> = dyn FnMut(&M) -> Result<M> + 'a;
/// Stream one completed requested-round record, also when retained history is disabled.
pub type LearningWorkflowTraceSink<'a, M, P, A> =
    dyn FnMut(&LearningWorkflowIteration<M, P, A>) -> Result<()> + 'a;

impl<M, P, A> Default for LearningWorkflowCallbacks<'_, M, P, A> {
    /// Provide no optional collaborators, without requiring model, state, or parameter defaults.
    fn default() -> Self {
        Self {
            initial_sampler: None,
            fitter: None,
            parameter_snapshotter: None,
            model_snapshotter: None,
            trace_sink: None,
        }
    }
}

/// Final live model, full observations, scientific work counts, and optional pre-update state records.
/// `Rc` shares an immutable record between history and the final checkpoint without requiring model or parameter cloning.
pub struct LearningWorkflowResult<M, P, A> {
    pub model: Option<M>,
    pub design_samples: Array2<f64>,
    pub measures: Array2<f64>,
    pub evaluation_ledger: Array2<f64>,
    pub history: Option<Vec<Rc<LearningWorkflowIteration<M, P, A>>>>,
    /// Latest retained pre-update snapshot, including a final empty round omitted from history and traces.
    pub final_checkpoint: Option<Rc<LearningWorkflowIteration<M, P, A>>>,
    pub evaluated_rows: usize,
    pub evaluator_calls: usize,
    pub model_fits: usize,
    /// Productive rounds only. A requested round without novel rows does not update the model.
    pub completed_rounds: usize,
    pub proposal_rounds: usize,
    pub prediction_work: LearningPredictionWork,
    pub initial_sampling_calls: usize,
    pub initial_proposed_rows: usize,
    pub stop_reason: LearningStopReason,
    pub effective_options: LearningWorkflowOptions,
    pub elapsed_seconds: f64,
}

/// Run native response learning from supplied designs, observations, a fitted model, or custom sampled initialization.
/// Designs and selected responses are finite sample-major matrices with positive widths. Historical designs need not be in the proposal box.
/// The evaluator returns a stable positive response width. Every new physical design must be inside the current inclusive box.
/// Three initialization attempts preserve the established thorough default. A fitted model spends no initialization fits or evaluations.
/// The request model returns latent uncertainty from `predict`, when the original model supports it.
/// Snapshots occur before physical evaluation and fitting. The caller's snapshot providers must create independent owned state.
/// Return scientific work counts and optional records. Callback errors propagate; external state and physical work cannot be rolled back.
#[allow(clippy::too_many_arguments)] // The algorithm keeps independent scientific collaborators and controls visible.
pub fn train_learning_workflow<M, F, E, S, P>(
    mut factory: F,
    mut evaluate: E,
    bounds: &DesignBox,
    initialization: LearningWorkflowInitialization<M>,
    strategy: &mut S,
    options: &LearningWorkflowOptions,
    callbacks: &mut LearningWorkflowCallbacks<'_, M, P, S::RoundState>,
    rng: &mut dyn RngCore,
) -> Result<LearningWorkflowResult<M, P, S::RoundState>>
where
    M: SurrogateModel,
    F: FnMut() -> Result<M>,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    S: LearningWorkflowStrategy + ?Sized,
{
    let started = Instant::now();
    validate_workflow(options, callbacks)?;
    let mut result = LearningWorkflowResult {
        model: None,
        design_samples: Array2::zeros((0, bounds.dimension())),
        measures: Array2::zeros((0, 0)),
        evaluation_ledger: initial_ledger(bounds, &options.run)?,
        history: options.run.retain_history.then(Vec::new),
        final_checkpoint: None,
        evaluated_rows: 0,
        evaluator_calls: 0,
        model_fits: 0,
        completed_rounds: 0,
        proposal_rounds: 0,
        prediction_work: LearningPredictionWork::default(),
        initial_sampling_calls: 0,
        initial_proposed_rows: 0,
        stop_reason: LearningStopReason::IterationsCompleted,
        effective_options: options.clone(),
        elapsed_seconds: 0.0,
    };

    match initialization {
        LearningWorkflowInitialization::Model(model) => {
            let data = model
                .training_data()
                .ok_or_else(crate::protocol::unfitted)?;
            validate_observations(
                data.samples.view(),
                data.measures.view(),
                bounds.dimension(),
                None,
            )?;
            result.design_samples = data.samples.clone();
            result.measures = data.measures.clone();
            result.model = Some(model);
        }
        LearningWorkflowInitialization::Observations { samples, measures } => {
            validate_observations(samples.view(), measures.view(), bounds.dimension(), None)?;
            result.design_samples = samples;
            result.measures = measures;
            if options.run.maximum_model_fits == Some(0) {
                result.stop_reason = LearningStopReason::FitBudget;
            } else {
                let mut model = factory()?;
                fit_workflow(
                    &mut model,
                    result.design_samples.view(),
                    result.measures.view(),
                    LearningFitStage {
                        operation: LearningFitOperation::Initial,
                        iteration: None,
                    },
                    callbacks,
                )?;
                result.model = Some(model);
                result.model_fits = 1;
            }
        }
        other => {
            // A zero fit budget prevents physical initialization work whose responses cannot be fitted.
            if let Some(reason) = workflow_budget_stop(options, 0, 0) {
                result.stop_reason = reason;
            } else {
                let mut initial = match other {
                    LearningWorkflowInitialization::Designs(samples) => {
                        validate_designs(samples.view(), bounds)?;
                        result.initial_proposed_rows = samples.nrows();
                        samples
                    }
                    LearningWorkflowInitialization::Sample { region } => {
                        let region = region.as_ref().unwrap_or(bounds);
                        validate_initial_region(region, bounds)?;
                        let mut selected = Array2::zeros((0, bounds.dimension()));
                        for _ in 0..3 {
                            result.initial_sampling_calls += 1;
                            let pool = if let Some(sampler) = &mut callbacks.initial_sampler {
                                sampler.sample(region, options.run.initial_evaluations, rng)?
                            } else {
                                uniform_design_box_sampler(
                                    region,
                                    options.run.initial_evaluations,
                                    rng,
                                )?
                            };
                            crate::regional_pool::validate_sampled_pool(
                                pool.view(),
                                region,
                                options.run.initial_evaluations,
                            )?;
                            result.initial_proposed_rows += pool.nrows();
                            let novel = novel_rows(
                                pool.view(),
                                result.evaluation_ledger.view(),
                                options.run.allow_repeated_evaluations,
                            )?;
                            selected = pool.select(Axis(0), &novel);
                            if selected.nrows() > 0 {
                                break;
                            }
                        }
                        selected
                    }
                    _ => unreachable!("historical initialization routes were handled above"),
                };
                let mut rows = novel_rows(
                    initial.view(),
                    result.evaluation_ledger.view(),
                    options.run.allow_repeated_evaluations,
                )?;
                if let Some(maximum) = options.run.max_evaluations {
                    rows.truncate(maximum);
                }
                initial = initial.select(Axis(0), &rows);
                if initial.nrows() == 0 {
                    result.stop_reason = LearningStopReason::NoNovelDesigns;
                } else {
                    let measures = evaluate(initial.view())?;
                    validate_observations(
                        initial.view(),
                        measures.view(),
                        bounds.dimension(),
                        None,
                    )?;
                    result.evaluated_rows = initial.nrows();
                    result.evaluator_calls = 1;
                    result.design_samples = initial;
                    result.measures = measures;
                    let mut model = factory()?;
                    fit_workflow(
                        &mut model,
                        result.design_samples.view(),
                        result.measures.view(),
                        LearningFitStage {
                            operation: LearningFitOperation::Initial,
                            iteration: None,
                        },
                        callbacks,
                    )?;
                    result.model = Some(model);
                    result.model_fits = 1;
                }
            }
        }
    }
    result.evaluation_ledger = append_unique(
        result.evaluation_ledger.view(),
        result.design_samples.view(),
    )?;
    if result.model.is_none() {
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    }
    let outputs = result.measures.ncols();
    strategy.validate(outputs)?;
    let last_requesting = (1..=options.run.iterations)
        .rev()
        .find(|&iteration| strategy.is_scheduled(iteration, outputs));
    let mut no_progress = 0;
    for iteration in 1..=options.run.iterations {
        if let Some(reason) =
            workflow_budget_stop(options, result.evaluated_rows, result.model_fits)
        {
            result.stop_reason = reason;
            break;
        }
        strategy.before_iteration(iteration)?;
        if !strategy.is_scheduled(iteration, outputs) {
            continue;
        }
        let round_started = Instant::now();
        let current = result
            .model
            .as_ref()
            .ok_or_else(crate::protocol::unfitted)?;
        let prediction_work = Cell::new(LearningPredictionWork::default());
        let view = LearningAcquisitionView {
            model: current,
            work: &prediction_work,
        };
        let request = CandidateRequest {
            model: &view,
            bounds,
            evaluation_ledger: result.evaluation_ledger.view(),
            allow_repeated_evaluations: options.run.allow_repeated_evaluations,
            requested_count: options
                .run
                .max_evaluations
                .map_or(options.run.batch_size, |maximum| {
                    options.run.batch_size.min(maximum - result.evaluated_rows)
                }),
        };
        let selections = strategy.propose(&request, iteration, rng)?;
        let acquisition_state = strategy.snapshot_state();
        let mut proposed = Array2::zeros((0, bounds.dimension()));
        let mut gains = Vec::new();
        for item in &selections {
            validate_workflow_selection(item, bounds)?;
            proposed = append_rows(proposed.view(), item.selection.designs.view())?;
            gains.extend(
                (0..item.selection.designs.nrows())
                    .map(|row| item.selection.acquisition.as_ref().map(|a| a[row])),
            );
        }
        let distinct = novel_rows(proposed.view(), result.evaluation_ledger.view(), false)?;
        let known_count = proposed.nrows() - distinct.len();
        let mut rows = if options.run.allow_repeated_evaluations {
            (0..proposed.nrows()).collect()
        } else {
            distinct
        };
        let novel_count = rows.len();
        let batch_allowance = match options.batch_policy {
            LearningBatchPolicy::ConfiguredBatch => options.run.batch_size,
            LearningBatchPolicy::AllProposals => usize::MAX,
        };
        let remaining = options
            .run
            .max_evaluations
            .map_or(batch_allowance, |maximum| {
                batch_allowance.min(maximum - result.evaluated_rows)
            });
        rows.truncate(remaining);
        let designs = proposed.select(Axis(0), &rows);
        let evaluated_repeats = if options.run.allow_repeated_evaluations {
            designs.nrows()
                - novel_rows(designs.view(), result.evaluation_ledger.view(), false)?.len()
        } else {
            0
        };
        let acquisition = rows.iter().map(|&row| gains[row]).collect();
        no_progress = if designs.nrows() == 0 {
            no_progress + 1
        } else {
            0
        };
        let final_round = Some(iteration) == last_requesting
            || no_progress >= options.run.maximum_no_progress_rounds
            || options
                .run
                .max_evaluations
                .is_some_and(|limit| result.evaluated_rows + designs.nrows() >= limit)
            || (designs.nrows() > 0
                && options
                    .run
                    .maximum_model_fits
                    .is_some_and(|limit| result.model_fits + 1 >= limit));
        let snapshot = capture_snapshot(current, iteration, final_round, options, callbacks)?;
        let training_samples_before_update = options
            .run
            .retain_training_snapshots
            .then(|| current.training_data().map(|data| data.samples.clone()))
            .flatten();
        let training_measures_before_update = options
            .run
            .retain_training_snapshots
            .then(|| current.training_data().map(|data| data.measures.clone()))
            .flatten();
        let work = prediction_work.get();
        add_prediction_work(&mut result.prediction_work, work)?;
        result.proposal_rounds += 1;
        let observed = if designs.nrows() == 0 {
            Array2::zeros((0, outputs))
        } else {
            let observed = evaluate(designs.view())?;
            validate_observations(
                designs.view(),
                observed.view(),
                bounds.dimension(),
                Some(outputs),
            )?;
            result.evaluated_rows += designs.nrows();
            result.evaluator_calls += 1;
            result.evaluation_ledger =
                append_unique(result.evaluation_ledger.view(), designs.view())?;
            result.design_samples = append_rows(result.design_samples.view(), designs.view())?;
            result.measures = append_rows(result.measures.view(), observed.view())?;
            match options.fit_policy {
                LearningFitPolicy::FreshFit => {
                    let mut model = factory()?;
                    fit_workflow(
                        &mut model,
                        result.design_samples.view(),
                        result.measures.view(),
                        LearningFitStage {
                            operation: LearningFitOperation::Replace,
                            iteration: Some(iteration),
                        },
                        callbacks,
                    )?;
                    result.model = Some(model);
                }
                LearningFitPolicy::AppendUpdate => {
                    fit_workflow(
                        result
                            .model
                            .as_mut()
                            .ok_or_else(crate::protocol::unfitted)?,
                        designs.view(),
                        observed.view(),
                        LearningFitStage {
                            operation: LearningFitOperation::Append,
                            iteration: Some(iteration),
                        },
                        callbacks,
                    )?;
                }
            }
            result.model_fits += 1;
            result.completed_rounds += 1;
            observed
        };
        let retain_round = designs.nrows() > 0 || options.retain_empty_rounds;
        let retain_checkpoint = options.snapshot.retain_final && snapshot.is_some();
        if retain_round || retain_checkpoint {
            let record = Rc::new(LearningWorkflowIteration {
                iteration,
                selections,
                designs,
                measures: observed,
                acquisition,
                acquisition_state,
                snapshot,
                training_samples_before_update,
                training_measures_before_update,
                prediction_work: work,
                skipped_repeated_rows: if options.run.allow_repeated_evaluations {
                    0
                } else {
                    known_count
                },
                repeated_evaluation_rows: evaluated_repeats,
                truncated_rows: novel_count - rows.len(),
                evaluated_rows: result.evaluated_rows,
                model_fits: result.model_fits,
                elapsed_seconds: round_started.elapsed().as_secs_f64(),
            });
            if retain_checkpoint {
                result.final_checkpoint = Some(Rc::clone(&record));
            }
            if retain_round {
                if let Some(sink) = &mut callbacks.trace_sink {
                    sink(&record)?;
                }
                if let Some(history) = &mut result.history {
                    history.push(record);
                }
            }
        }
        if no_progress >= options.run.maximum_no_progress_rounds {
            result.stop_reason = LearningStopReason::NoNovelDesigns;
            break;
        }
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Reject incoherent snapshot providers and invalid scientific controls before external work.
fn validate_workflow<M, P, A>(
    options: &LearningWorkflowOptions,
    callbacks: &LearningWorkflowCallbacks<'_, M, P, A>,
) -> Result<()> {
    validate_learning_options(&options.run)?;
    let policy = &options.snapshot;
    let parameters = policy.mode == LearningSnapshotMode::Parameters;
    let models = matches!(
        policy.mode,
        LearningSnapshotMode::Checkpoints | LearningSnapshotMode::FullModels
    );
    if policy.cadence == 0
        || parameters != callbacks.parameter_snapshotter.is_some()
        || models != callbacks.model_snapshotter.is_some()
        || (policy.mode == LearningSnapshotMode::FullModels
            && (policy.cadence != 1 || !policy.retain_final))
    {
        return Err(DesignOptError::InvalidInput("snapshot mode requires matching independent snapshot providers and a positive cadence; full models require cadence one and final retention".into()));
    }
    Ok(())
}

/// Validate finite historical paired matrices, positive widths, and an optional stable response width.
fn validate_observations(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    width: usize,
    outputs: Option<usize>,
) -> Result<()> {
    validate_query(x, width)?;
    if x.nrows() == 0
        || x.nrows() != y.nrows()
        || y.ncols() == 0
        || outputs.is_some_and(|count| count != y.ncols())
        || !y.iter().all(|v| v.is_finite())
    {
        return Err(DesignOptError::Evaluation("workflow responses must be finite nonempty paired rows with a stable positive output width".into()));
    }
    Ok(())
}

/// Check an optional initial sampling box as a closed subset of the physical proposal domain.
fn validate_initial_region(region: &DesignBox, bounds: &DesignBox) -> Result<()> {
    if region.dimension() != bounds.dimension()
        || (0..bounds.dimension())
            .any(|j| region.lower()[j] < bounds.lower()[j] || region.upper()[j] > bounds.upper()[j])
    {
        return Err(DesignOptError::InvalidInput(
            "initial sampling region must be inside the proposal box with the same dimension"
                .into(),
        ));
    }
    Ok(())
}

/// Apply scientific budgets before proposal callbacks and acquisition-state updates.
fn workflow_budget_stop(
    options: &LearningWorkflowOptions,
    evaluated: usize,
    fits: usize,
) -> Option<LearningStopReason> {
    if options
        .run
        .max_evaluations
        .is_some_and(|limit| evaluated >= limit)
    {
        Some(LearningStopReason::EvaluationBudget)
    } else if options
        .run
        .maximum_model_fits
        .is_some_and(|limit| fits >= limit)
    {
        Some(LearningStopReason::FitBudget)
    } else {
        None
    }
}

/// Dispatch the explicit fit stage. Custom fitter errors propagate without pretending the operation succeeded.
fn fit_workflow<M: SurrogateModel, P, A>(
    model: &mut M,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    stage: LearningFitStage,
    callbacks: &mut LearningWorkflowCallbacks<'_, M, P, A>,
) -> Result<()> {
    if let Some(fitter) = &mut callbacks.fitter {
        fitter.fit(model, x, y, stage)
    } else if stage.operation == LearningFitOperation::Append {
        model.update(x, y)
    } else {
        model.fit(x, y)
    }
}

/// Capture selected pre-update state. Provider output must not share mutable state with later model changes.
fn capture_snapshot<M, P, A>(
    model: &M,
    iteration: usize,
    final_round: bool,
    options: &LearningWorkflowOptions,
    callbacks: &mut LearningWorkflowCallbacks<'_, M, P, A>,
) -> Result<Option<LearningWorkflowSnapshot<M, P>>> {
    let policy = &options.snapshot;
    if !iteration.is_multiple_of(policy.cadence) && !(policy.retain_final && final_round) {
        return Ok(None);
    }
    match policy.mode {
        LearningSnapshotMode::MetricsOnly => Ok(None),
        LearningSnapshotMode::Parameters => {
            let provider = callbacks.parameter_snapshotter.as_mut().ok_or_else(|| {
                DesignOptError::InvalidInput("parameter snapshot provider missing".into())
            })?;
            Ok(Some(LearningWorkflowSnapshot::Parameters(provider(model)?)))
        }
        LearningSnapshotMode::Checkpoints | LearningSnapshotMode::FullModels => {
            let provider = callbacks.model_snapshotter.as_mut().ok_or_else(|| {
                DesignOptError::InvalidInput("model snapshot provider missing".into())
            })?;
            Ok(Some(LearningWorkflowSnapshot::Model(Box::new(provider(
                model,
            )?))))
        }
    }
}

/// Validate selected coordinates, optional gains, and regional-label alignment before physical evaluation.
fn validate_workflow_selection(item: &LearningWorkflowSelection, bounds: &DesignBox) -> Result<()> {
    validate_designs(item.selection.designs.view(), bounds)?;
    if item.selection.acquisition.as_ref().is_some_and(|a| {
        a.len() != item.selection.designs.nrows() || !a.iter().all(|v| v.is_finite())
    }) || item
        .is_in_requested_region
        .as_ref()
        .is_some_and(|a| a.len() != item.selection.designs.nrows())
    {
        return Err(DesignOptError::InvalidInput(
            "workflow gains and regional labels must align with selected finite rows".into(),
        ));
    }
    Ok(())
}

/// Append only novel coordinates, preserving first occurrence order independently of repeated physical evaluations.
fn append_unique(ledger: ArrayView2<'_, f64>, rows: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    let all = append_rows(ledger, rows)?;
    let selected = novel_rows(all.view(), Array2::zeros((0, all.ncols())).view(), false)?;
    Ok(all.select(Axis(0), &selected))
}

/// Sum actual query counts without integer wraparound.
fn add_prediction_work(
    total: &mut LearningPredictionWork,
    work: LearningPredictionWork,
) -> Result<()> {
    total.calls = total
        .calls
        .checked_add(work.calls)
        .ok_or_else(|| DesignOptError::Numerical("prediction call count overflow".into()))?;
    total.rows = total
        .rows
        .checked_add(work.rows)
        .ok_or_else(|| DesignOptError::Numerical("prediction row count overflow".into()))?;
    Ok(())
}

/// Immutable latent-prediction view. No mutable model reference is exposed to a candidate strategy.
struct LearningAcquisitionView<'a, M> {
    model: &'a M,
    work: &'a Cell<LearningPredictionWork>,
}

impl<M: SurrogateModel> PredictionModel for LearningAcquisitionView<'_, M> {
    /// Count the actual batch and return the underlying model's latent prediction convention.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        let mut work = self.work.get();
        add_prediction_work(
            &mut work,
            LearningPredictionWork {
                calls: 1,
                rows: x.nrows(),
            },
        )?;
        self.work.set(work);
        self.model.predict_latent(x)
    }
}

impl<M: SurrogateModel> TrainableModel for LearningAcquisitionView<'_, M> {
    /// Reject mutation of a read-only acquisition view. Immutable request references cannot invoke this method.
    fn fit(&mut self, _x: ArrayView2<'_, f64>, _y: ArrayView2<'_, f64>) -> Result<()> {
        Err(DesignOptError::InvalidInput(
            "the acquisition model view is read-only".into(),
        ))
    }
    /// Preserve the original fitted predictor-count metadata.
    fn n_predictors(&self) -> Option<usize> {
        self.model.n_predictors()
    }
}

impl<M: SurrogateModel> SurrogateModel for LearningAcquisitionView<'_, M> {
    /// Borrow the original retained finite data without creating a model snapshot.
    fn training_data(&self) -> Option<&TrainingData> {
        self.model.training_data()
    }
}
