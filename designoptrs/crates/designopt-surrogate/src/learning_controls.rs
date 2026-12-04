//! Configurable response-learning loop: [`train_learning_workflow`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::learning::{
    append_rows, validate_designs, validate_initial_evaluations, validate_learning_options,
};
use crate::protocol::{appended_raw_rows, validate_query};
use crate::{
    BoxSamplingFunction, CandidateRequest, CandidateSelection, CandidateStrategy,
    LearningRunOptions, LearningStopReason, LineSearchSamplingDiagnostics,
    LineSearchSamplingResult, OptimalSamplingDiagnostics, OptimalSamplingResult, Prediction,
    PredictionModel, RegionalSamplingDiagnostics, RegionalSamplingResult, ResponseLimits,
    SurrogateModel, TrainableModel, TrainingData, novel_rows, uniform_design_box_sampler,
};
use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::RngCore;
use std::{cell::Cell, rc::Rc, time::Instant};

/// State that a round keeps of the model before its physical evaluation and model update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningSnapshotMode {
    /// Keep no model state. The round records keep only their counts and designs.
    MetricsOnly,
    /// Keep the payload of [`LearningWorkflowCallbacks::parameter_snapshotter`], which must be set.
    Parameters,
    /// Keep a model copy from [`LearningWorkflowCallbacks::model_snapshotter`] at the snapshot cadence.
    Checkpoints,
    /// Keep a model copy from [`LearningWorkflowCallbacks::model_snapshotter`] before every productive update.
    /// Requires `cadence` 1 and `retain_final` true.
    FullModels,
}

/// Which rounds keep a snapshot, in [`LearningWorkflowIteration::snapshot`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningSnapshotPolicy {
    /// Kind of state to keep. Default: [`LearningSnapshotMode::FullModels`].
    ///
    /// The model modes copy a full model per kept round, which can cost much memory and time.
    pub mode: LearningSnapshotMode,
    /// Positive interval between snapshots, counted in productive updates. Default: `1`.
    ///
    /// The first update and every `cadence`-th update keep a snapshot. A round without a novel design does not
    /// count.
    pub cadence: usize,
    /// Also keep the state before the final update in [`LearningWorkflowResult::final_checkpoint`]. Default: `true`.
    ///
    /// When the final update is off cadence, the run holds one pending copy per productive round until it knows
    /// which update is the final one. `false` avoids these copies.
    pub retain_final: bool,
}

impl Default for LearningSnapshotPolicy {
    /// Keep a full model before every productive update.
    fn default() -> Self {
        Self {
            mode: LearningSnapshotMode::FullModels,
            cadence: 1,
            retain_final: true,
        }
    }
}

/// How a productive round updates the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningFitPolicy {
    /// Fit a new model from the factory on all raw observations.
    ///
    /// The new model first receives [`SurrogateModel::carry_selection_from`] with the current model, so a model
    /// with a search interval can continue its refit schedule. Other models ignore it.
    FreshFit,
    /// Update the current model with the new batch only, by its own update rule.
    AppendUpdate,
}

/// How many novel proposals a round evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningBatchPolicy {
    /// At most [`LearningRunOptions::batch_size`] designs.
    ConfiguredBatch,
    /// Every novel proposal. Both policies respect [`LearningRunOptions::max_evaluations`].
    AllProposals,
}

/// Options of [`train_learning_workflow`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningWorkflowOptions {
    /// Iterations, batch size, evaluation budget, and history controls. Default: [`LearningRunOptions::default`].
    pub run: LearningRunOptions,
    /// Model update of a productive round. Default: [`LearningFitPolicy::FreshFit`].
    pub fit_policy: LearningFitPolicy,
    /// Number of designs per round. Default: [`LearningBatchPolicy::ConfiguredBatch`].
    pub batch_policy: LearningBatchPolicy,
    /// Pre-update snapshots. Default: [`LearningSnapshotPolicy::default`].
    pub snapshot: LearningSnapshotPolicy,
    /// Keep and stream the records of scheduled rounds without a novel design. Default: `false`.
    ///
    /// An unscheduled round never makes a record. The final checkpoint does not depend on this option.
    pub retain_empty_rounds: bool,
    /// Stop after a scheduled round without a novel design. Default: `true`.
    ///
    /// `false` continues with the later rounds, which can still find novel designs. An unscheduled round never
    /// stops the run.
    pub stop_without_progress: bool,
    /// Return the accepted training rows of the model in [`LearningWorkflowResult::design_samples`] and
    /// [`LearningWorkflowResult::measures`], instead of all raw observations. Default: `false`.
    pub retain_accepted_training_rows: bool,
}

impl Default for LearningWorkflowOptions {
    /// Use fresh fits, the configured batch size, and full pre-update models.
    fn default() -> Self {
        Self {
            run: LearningRunOptions::default(),
            fit_policy: LearningFitPolicy::FreshFit,
            batch_policy: LearningBatchPolicy::ConfiguredBatch,
            snapshot: LearningSnapshotPolicy::default(),
            retain_empty_rounds: false,
            stop_without_progress: true,
            retain_accepted_training_rows: false,
        }
    }
}

impl LearningWorkflowOptions {
    /// Top-down preset: append updates, all novel proposals, kept empty rounds, no stop without progress, and
    /// accepted training rows. The other options keep their defaults.
    pub fn top_down() -> Self {
        Self {
            fit_policy: LearningFitPolicy::AppendUpdate,
            batch_policy: LearningBatchPolicy::AllProposals,
            retain_empty_rounds: true,
            stop_without_progress: false,
            retain_accepted_training_rows: true,
            ..Self::default()
        }
    }
}

/// Start of a learning run. Supplied observations and the rows of a fitted model can lie outside the bounds.
pub enum LearningWorkflowInitialization<M> {
    /// Evaluate these finite designs inside the bounds, after the novelty filter and the evaluation budget.
    Designs(Array2<f64>),
    /// Fit supplied observations without an evaluation. The responses must not hold NaN. The model drops rows
    /// with an infinite response.
    Observations {
        /// Designs, one row per observation.
        samples: Array2<f64>,
        /// Responses, one row per design.
        measures: Array2<f64>,
    },
    /// Continue from a fitted model and its finite training data, without a fit or an evaluation.
    Model(M),
    /// Draw [`LearningRunOptions::initial_evaluations`] designs once, capped by the budget, and evaluate the novel
    /// ones.
    Sample {
        /// Sampling box, a subset of the bounds. `None` uses the bounds.
        region: Option<DesignBox>,
    },
}

/// Model operation that a [`LearningModelFitter`] must perform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningFitOperation {
    /// First fit of a new run, on the initial rows.
    Initial,
    /// Fit of a new model on all raw observations ([`LearningFitPolicy::FreshFit`]).
    Replace,
    /// Update of the current model with the new batch ([`LearningFitPolicy::AppendUpdate`]).
    Append,
}

/// Fit operation and round number of one fit.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct LearningFitStage {
    /// Requested operation.
    pub operation: LearningFitOperation,
    /// One-based round number; `None` for the initial fit.
    pub iteration: Option<usize>,
}

/// Custom fit of a learning run, for example with typed options or observation weights.
///
/// A fitter that fails must leave the model at its last valid fit. Closures with the signature of
/// [`LearningModelFitter::fit`] implement this trait.
pub trait LearningModelFitter<M> {
    /// Fit paired designs and responses without NaN. The model drops regression rows with an infinite response.
    /// An `Append` stage receives only the new batch; the other stages receive all rows.
    fn fit(
        &mut self,
        model: &mut M,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        stage: LearningFitStage,
    ) -> Result<()>;

    /// Check that this fitter can fit `model`. The default accepts every model.
    ///
    /// The input is a new model from the factory, or the model of [`LearningWorkflowInitialization::Model`].
    /// [`train_learning_workflow`] calls it before the initial evaluation (for a resumed model, before any other
    /// work) and before each [`LearningFitPolicy::FreshFit`] fit. So a fitter that cannot use the initial model fails
    /// before the initial evaluation. A round evaluates its designs before it creates and checks a fresh model.
    ///
    /// # Errors
    ///
    /// The error that stops the run.
    fn validate_model(&mut self, _model: &M) -> Result<()> {
        Ok(())
    }
}

impl<M, F> LearningModelFitter<M> for F
where
    F: FnMut(&mut M, ArrayView2<'_, f64>, ArrayView2<'_, f64>, LearningFitStage) -> Result<()>,
{
    /// Call the closure with the model, the rows, and the stage.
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

/// Weight of each training row of one fit, from the selected responses and the response limits.
///
/// Closures with the signature of [`TrainingWeightFunction::weights`] implement this trait.
pub trait TrainingWeightFunction {
    /// Return one observation weight per row of `measures`.
    ///
    /// `measures` holds the selected responses of the fit rows in fit order, one column per response. A signed
    /// infinity marks a rejected design. `limits` holds the response limits of the run; a missing lower limit is
    /// negative infinity and a missing upper limit is positive infinity. [`TrainingWeightFitter`] sets the weight of
    /// a rejected row to zero, and the model checks the other values.
    ///
    /// # Errors
    ///
    /// The error that stops the run.
    fn weights(
        &mut self,
        measures: ArrayView2<'_, f64>,
        limits: &ResponseLimits,
    ) -> Result<Array1<f64>>;
}

impl<F> TrainingWeightFunction for F
where
    F: FnMut(ArrayView2<'_, f64>, &ResponseLimits) -> Result<Array1<f64>>,
{
    /// Call the closure with the fit responses and the limits.
    fn weights(
        &mut self,
        measures: ArrayView2<'_, f64>,
        limits: &ResponseLimits,
    ) -> Result<Array1<f64>> {
        self(measures, limits)
    }
}

/// Learning fitter that recomputes the observation weights of every row at every fit.
///
/// A good or bad label depends only on where the predicted response crosses a limit. An ordinary least-squares fit
/// gives every row the same weight. When the model cannot follow the response everywhere, rows far from the limits
/// can then move the predicted limit crossing away from the true one. Weights that are large near a limit make the
/// rows near the limit dominate the fit. This is weighted least squares, here a local fit near the limits. The
/// weights use evaluated responses, not predictions, so they do not depend on the current model. Weights cannot
/// repair a model that is too simple near the limits. A narrow weight profile leaves fewer effective rows, which
/// can make the fit rank deficient.
///
/// Before each fit, the fitter calls `function.weights(measures, &limits)` with the selected responses of the fit
/// rows. It then fits the model with [`TrainableModel::fit_weighted`] and these weights:
/// - `Initial` and `Replace` stages fit the rows that the workflow passes, in their order. A new run passes the
///   evaluated initial rows in evaluation order.
/// - `Append` stages refit all rows: the model's retained training rows in their stored order, followed by the new
///   batch as evaluated. A new batch without a finite row is an error, as for an append update.
/// - The weight of each row with a nonfinite response (a rejected design) becomes zero. The model leaves that row
///   out, so its weight has no effect, and a weight function need not handle infinity (`inf - inf` is NaN).
/// - `validate_model` rejects a model whose [`TrainableModel::supports_sample_weights`] is false. The workflow calls
///   it before any physical evaluation.
///
/// An append stage is a complete refit through `fit_weighted`, so a model's own update rule (for example a search
/// interval or a warm start) does not apply. A resumed model keeps its fit until the first update, so no weight call
/// happens before it. Pass the limits that the strategy uses; for top-down learning, these are
/// [`ScheduledTopDownStrategy::limits`](crate::ScheduledTopDownStrategy::limits).
/// The fitter slot of [`LearningWorkflowCallbacks`] holds one collaborator, so training weights and another custom
/// fitter cannot both be set.
pub struct TrainingWeightFitter<'a> {
    /// Response limits passed to every weight call. Each fit validates them against the response width.
    pub limits: ResponseLimits,
    /// Caller weight rule, called once before every fit.
    pub function: &'a mut dyn TrainingWeightFunction,
}

impl<'a> TrainingWeightFitter<'a> {
    /// Combine the response limits and the weight rule of one learning run.
    pub fn new(limits: ResponseLimits, function: &'a mut dyn TrainingWeightFunction) -> Self {
        Self { limits, function }
    }
}

impl<M: SurrogateModel> LearningModelFitter<M> for TrainingWeightFitter<'_> {
    /// Fit the rows of the stage with recomputed weights, in the row order of [`TrainingWeightFitter`].
    ///
    /// A failed fit keeps the last fit of the model.
    ///
    /// # Errors
    ///
    /// An append batch without a finite row or with another width, limits that do not match the response width,
    /// an error of the weight function, [`DesignOptError::InvalidInput`] for a weight count other than the row
    /// count, and the weight validation of the model.
    fn fit(
        &mut self,
        model: &mut M,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        stage: LearningFitStage,
    ) -> Result<()> {
        let appended;
        let (rows, values) = match stage.operation {
            LearningFitOperation::Append => {
                appended = appended_raw_rows(model.training_data(), samples, measures)?;
                (appended.0.view(), appended.1.view())
            }
            LearningFitOperation::Initial | LearningFitOperation::Replace => (samples, measures),
        };
        self.limits.validate(values.ncols())?;
        let mut weights = self.function.weights(values, &self.limits)?;
        if weights.len() != values.nrows() {
            return Err(DesignOptError::InvalidInput(
                "training weights must hold one weight per fit row".into(),
            ));
        }
        for (weight, row) in weights.iter_mut().zip(values.rows()) {
            if !row.iter().all(|value| value.is_finite()) {
                *weight = 0.0;
            }
        }
        model.fit_weighted(rows, values, Some(weights.view()))
    }

    /// Reject a model that cannot fit with supplied weights, before any physical evaluation.
    fn validate_model(&mut self, model: &M) -> Result<()> {
        if model.supports_sample_weights() {
            Ok(())
        } else {
            Err(DesignOptError::InvalidInput(
                "training weights require a model that supports sample weights".into(),
            ))
        }
    }
}

/// Pre-update state that a snapshot provider created. The workflow never builds a snapshot from training arrays.
pub enum LearningWorkflowSnapshot<M, P> {
    /// Payload of [`LearningWorkflowCallbacks::parameter_snapshotter`].
    Parameters(P),
    /// Model copy of [`LearningWorkflowCallbacks::model_snapshotter`].
    Model(Box<M>),
}

/// Diagnostics of a built-in sampling strategy, attached to its [`LearningWorkflowSelection`].
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningSamplingEvidence {
    /// Two-ray line-search sampling.
    TwoRay(Box<LineSearchSamplingDiagnostics>),
    /// Regional-pool sampling.
    RegionalPool(Box<RegionalSamplingDiagnostics>),
    /// Optimal-acquisition sampling.
    Optimal(Box<OptimalSamplingDiagnostics>),
}

/// Result of one candidate request of a round.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningWorkflowSelection {
    /// Proposed designs and their optional acquisition values.
    pub selection: CandidateSelection,
    /// For each proposed design, whether it lies in the requested region; `None` when the strategy has no region.
    pub is_in_requested_region: Option<Array1<bool>>,
    /// Diagnostics of a built-in sampling strategy; `None` for other strategies.
    pub evidence: Option<LearningSamplingEvidence>,
}

impl From<CandidateSelection> for LearningWorkflowSelection {
    /// Wrap a strategy result without region labels or diagnostics.
    fn from(selection: CandidateSelection) -> Self {
        Self {
            selection,
            is_in_requested_region: None,
            evidence: None,
        }
    }
}

impl From<LineSearchSamplingResult> for LearningWorkflowSelection {
    /// Move the two-ray result and its diagnostics into a request record.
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
    /// Move the regional-pool result and its diagnostics into a request record.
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
    /// Move the optimal-acquisition result and its diagnostics into a request record.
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

/// Proposal rule of [`train_learning_workflow`].
///
/// A round can issue several requests; all of them see the same pre-round model and evaluation ledger. Every
/// [`CandidateStrategy`] implements this trait with one request per round and no round state.
pub trait LearningWorkflowStrategy {
    /// Diagnostics of the strategy after each round, kept in [`LearningWorkflowIteration::strategy_diagnostics`].
    type RoundState;
    /// Check the strategy controls against the response width `outputs`, before the first round.
    /// The default accepts every width.
    ///
    /// # Errors
    ///
    /// The error that stops the run.
    fn validate(&self, _outputs: usize) -> Result<()> {
        Ok(())
    }
    /// Return whether round `iteration` (one-based) issues requests. The default schedules every round.
    ///
    /// The answer must be deterministic and must not draw random numbers, because the run also uses it to find the
    /// last scheduled round.
    fn is_scheduled(&self, _iteration: usize, _outputs: usize) -> bool {
        true
    }
    /// Return the diagnostics of the round as owned data, independent of later strategy changes.
    fn snapshot_state(&self) -> Self::RoundState;
    /// Return the proposals of round `iteration`: finite designs inside the bounds, with optional diagnostics.
    ///
    /// # Errors
    ///
    /// The error that stops the run.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>>;
}

impl<S: CandidateStrategy + ?Sized> LearningWorkflowStrategy for S {
    type RoundState = ();
    /// Return no round state.
    fn snapshot_state(&self) {}
    /// Return the result of one [`CandidateStrategy::select`] call.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        _iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        Ok(vec![self.select(request, rng)?.into()])
    }
}

/// Prediction calls and query rows that the strategy made through the read-only model view.
/// Physical evaluations and fits do not count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct LearningPredictionWork {
    /// Prediction calls.
    pub calls: usize,
    /// Query rows over all calls.
    pub rows: usize,
}

/// Record of one scheduled round. The snapshot describes the model before the evaluation and update of the round.
pub struct LearningWorkflowIteration<M, P, A> {
    /// One-based round number.
    pub iteration: usize,
    /// Results of the candidate requests of the round, before the novelty filter.
    pub selections: Vec<LearningWorkflowSelection>,
    /// Evaluated designs; no row for a round without a novel design.
    pub designs: Array2<f64>,
    /// Responses of `designs`, one row per design.
    pub measures: Array2<f64>,
    /// Acquisition value of each evaluated design. A missing value stays `None`; it is not replaced with zero or a
    /// probability.
    pub acquisition: Vec<Option<f64>>,
    /// Strategy diagnostics after the proposal ([`LearningWorkflowStrategy::snapshot_state`]).
    pub strategy_diagnostics: Rc<A>,
    /// Pre-update state, as [`LearningSnapshotPolicy`] selects; `None` for a round without a snapshot.
    pub snapshot: Option<LearningWorkflowSnapshot<M, P>>,
    /// Copy of the training designs of the model before the update, when
    /// [`LearningRunOptions::retain_training_snapshots`] is set. It is not a complete model checkpoint.
    pub training_samples_before_update: Option<Array2<f64>>,
    /// Copy of the training responses of the model before the update, with the same condition.
    pub training_measures_before_update: Option<Array2<f64>>,
    /// Prediction work of the strategy in this round.
    pub prediction_work: LearningPredictionWork,
    /// Proposals that the novelty filter removed, because they repeat an evaluated design or an earlier proposal.
    /// `0` when repeated evaluations are allowed.
    pub skipped_repeated_rows: usize,
    /// Evaluated designs that repeat an evaluated design; nonzero only when repeated evaluations are allowed.
    pub repeated_evaluation_rows: usize,
    /// Accepted proposals that the batch policy or the evaluation budget removed.
    pub truncated_rows: usize,
    /// Evaluated designs of the run after this round, including the initial evaluation.
    pub evaluated_rows: usize,
    /// Model fits of the run after this round, including the initial fit.
    pub model_fits: usize,
    /// Wall-clock time of the round, in seconds.
    pub elapsed_seconds: f64,
}

/// Optional collaborators of [`train_learning_workflow`].
///
/// A snapshot provider must return owned state that does not share mutable data with the live model, because the
/// workflow cannot deep-copy arbitrary shared state. The workflow does not roll back callback state. A callback
/// error stops the run; completed physical evaluations cannot be undone.
pub struct LearningWorkflowCallbacks<'a, M, P = (), A = ()> {
    /// Sampler of the [`LearningWorkflowInitialization::Sample`] start. `None` draws uniformly in the box.
    pub initial_sampler: Option<&'a mut dyn BoxSamplingFunction>,
    /// Custom fit. `None` calls [`TrainableModel::fit`] for the initial and fresh fits, and
    /// [`SurrogateModel::update`] for append updates.
    pub fitter: Option<&'a mut dyn LearningModelFitter<M>>,
    /// Provider of [`LearningSnapshotMode::Parameters`]. It must be set exactly in that mode.
    pub parameter_snapshotter: Option<&'a mut LearningParameterSnapshotter<'a, M, P>>,
    /// Provider of [`LearningSnapshotMode::Checkpoints`] and [`LearningSnapshotMode::FullModels`]. It must not be
    /// set in the other modes.
    pub model_snapshotter: Option<&'a mut LearningModelSnapshotter<'a, M>>,
    /// Receiver of each round record as the round completes, also when the history is not kept.
    pub trace_sink: Option<&'a mut LearningWorkflowTraceSink<'a, M, P, A>>,
}

/// Create an owned parameter payload from the fitted model before an update.
pub type LearningParameterSnapshotter<'a, M, P> = dyn FnMut(&M) -> Result<P> + 'a;
/// Create an independent complete model copy. A model with shared mutable callbacks needs its own copy rule.
pub type LearningModelSnapshotter<'a, M> = dyn FnMut(&M) -> Result<M> + 'a;
/// Receive one completed round record.
pub type LearningWorkflowTraceSink<'a, M, P, A> =
    dyn FnMut(&LearningWorkflowIteration<M, P, A>) -> Result<()> + 'a;

impl<M, P, A> Default for LearningWorkflowCallbacks<'_, M, P, A> {
    /// Set no collaborator.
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

/// Result of [`train_learning_workflow`].
///
/// The history and the final checkpoint share their records through `Rc`, so the model and the parameters need no
/// `Clone`.
pub struct LearningWorkflowResult<M, P, A> {
    /// Final model.
    pub model: Option<M>,
    /// All raw observed designs in observation order, or the accepted training rows of the model with
    /// [`LearningWorkflowOptions::retain_accepted_training_rows`].
    pub design_samples: Array2<f64>,
    /// Responses of `design_samples`, one row per design.
    pub measures: Array2<f64>,
    /// Distinct observed designs in first-observation order.
    pub evaluation_ledger: Array2<f64>,
    /// Records of the kept rounds; `None` when [`LearningRunOptions::retain_history`] is false.
    pub history: Option<Vec<Rc<LearningWorkflowIteration<M, P, A>>>>,
    /// Record of the last productive round, with its pre-update state; `None` without
    /// [`LearningSnapshotPolicy::retain_final`]. Rounds without a novel design leave it unchanged.
    pub final_checkpoint: Option<Rc<LearningWorkflowIteration<M, P, A>>>,
    /// Evaluated designs, including the initial evaluation.
    pub evaluated_rows: usize,
    /// Calls of the evaluator, including the initial evaluation.
    pub evaluator_calls: usize,
    /// Model fits and updates, including the initial fit.
    pub model_fits: usize,
    /// Productive rounds: rounds that evaluated at least one design and updated the model.
    pub completed_rounds: usize,
    /// Scheduled rounds that asked the strategy for proposals, productive or not.
    pub proposal_rounds: usize,
    /// Prediction work of the strategy over all rounds.
    pub prediction_work: LearningPredictionWork,
    /// Sampler calls of the initialization: `1` for [`LearningWorkflowInitialization::Sample`], otherwise `0`.
    pub initial_sampling_calls: usize,
    /// Initial designs before the novelty filter and the budget; `0` for a start from observations or a model.
    pub initial_proposed_rows: usize,
    /// Reason why the run stopped.
    pub stop_reason: LearningStopReason,
    /// Options of the run.
    pub effective_options: LearningWorkflowOptions,
    /// Wall-clock time of the run, in seconds.
    pub elapsed_seconds: f64,
}

/// Run an active-learning loop with configurable start, fit, batch, and snapshot policies.
///
/// The run starts from one [`LearningWorkflowInitialization`]. Each scheduled round then asks `strategy` for
/// proposals, removes designs that the evaluation ledger already holds, applies the batch policy and the evaluation
/// budget, evaluates the rest with `evaluate`, and updates the model by the fit policy. The strategy sees the
/// model through a read-only view that counts the prediction work and returns the latent uncertainty of the
/// model, where it has one. Snapshots capture the model before the evaluation and update of a round.
///
/// Designs are finite, one row per design, and every new design must lie inside the closed box `bounds`.
/// Responses can hold a signed infinity for a rejected design, but never NaN. The evaluator must return the same
/// positive response width at every call. A new run calls `factory` once after the novelty filter and before the
/// initial evaluation, so a factory error costs no evaluation. [`LearningModelFitter::validate_model`] checks the
/// initial model before the initial evaluation, a resumed model before any other work, and each
/// [`LearningFitPolicy::FreshFit`] model after the evaluation of its round and before its fit.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid options or observations, a snapshot provider that does not match
/// the snapshot mode, a proposal outside the bounds, or an initialization without an evaluation budget or without a
/// novel design. [`DesignOptError::Evaluation`] for responses (evaluated or supplied) with the wrong shape or a
/// NaN. Errors of the factory, the evaluator, the strategy, the fitter, and the callbacks propagate. A run that
/// fails keeps no partial result; completed physical evaluations cannot be undone.
///
/// # Progress records
///
/// The run writes live records through the `log` facade, with the target
/// `designopt_surrogate::learning_controls`. `K` is the one-based iteration, `N` a count, and `T` a stage time:
/// - `Info` `Performing initial sampling...` before the `Sample` initialization draws its designs.
/// - `Info` `Initial model fitted: new evaluations N; evaluation T s, fitting T s` after the initial fit of the
///   `Designs`, `Sample`, and `Observations` initializations. Supplied observations report `new evaluations 0` and
///   evaluation 0. A resumed `Model` writes no such record.
/// - `Warn` `No candidate request scheduled. Skipping iteration K.` for a round that the strategy does not schedule
///   ([`LearningWorkflowStrategy::is_scheduled`]).
/// - `Info` `Starting iteration K...` when a scheduled round starts, after the budget check.
/// - `Warn` `No new points to evaluate found in iteration K. Stopping.` for a scheduled round without a novel
///   design when `stop_without_progress` is true, or `... Continuing.` when it is false.
/// - `Info` `Done with iteration K: new evaluations N; proposal T s, evaluation T s, fitting T s` at the end of
///   every scheduled round, also of an empty one, after the warning and after the trace sink.
///   It is written also when the round keeps no record (`retain_empty_rounds: false`).
/// - `Info` `Completed N rounds; REASON` once at the end. `N` is `completed_rounds`, the productive rounds, and
///   `REASON` is [`LearningStopReason::as_str`].
///
/// Each `T` is a wall-clock time in seconds ([`Instant`]) with three significant digits in the general format
/// of [`format_general`]. The proposal stage covers the strategy, its round
/// diagnostics, the novelty filter, and the budget truncation, but not the model snapshots and the training-row
/// copies. The evaluation stage covers the evaluator call and its output check. The fitting stage covers the
/// model creation and fit, or the append update. A skipped stage reports 0. The crate installs no logger, so
/// the application selects the records with its backend. The records change no result, count, or random draw.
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
        evaluation_ledger: Array2::zeros((0, bounds.dimension())),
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

    // Initialization retains raw evaluation coordinates independently of the model's accepted rows.
    match initialization {
        LearningWorkflowInitialization::Model(model) => {
            // A resumed model keeps its fit. The fitter checks it before any other work of the run.
            validate_fitter_model(&model, callbacks)?;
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
            let fitting_started = Instant::now();
            let mut model = factory()?;
            validate_fitter_model(&model, callbacks)?;
            fit_workflow(
                &mut model,
                samples.view(),
                measures.view(),
                LearningFitStage {
                    operation: LearningFitOperation::Initial,
                    iteration: None,
                },
                callbacks,
            )?;
            // Supplied observations cost no evaluation.
            log::info!(
                "Initial model fitted: new evaluations {}; evaluation {} s, fitting {} s",
                0,
                format_general(0.0, 3),
                format_general(fitting_started.elapsed().as_secs_f64(), 3)
            );
            result.design_samples = samples;
            result.measures = measures;
            result.model = Some(model);
            result.model_fits = 1;
        }
        other => {
            if options.run.max_evaluations == Some(0) {
                return Err(DesignOptError::InvalidInput(
                    "initialization requires an evaluation".into(),
                ));
            }
            let mut initial = match other {
                LearningWorkflowInitialization::Designs(samples) => {
                    validate_designs(samples.view(), bounds)?;
                    result.initial_proposed_rows = samples.nrows();
                    samples
                }
                LearningWorkflowInitialization::Sample { region } => {
                    let region = region.as_ref().unwrap_or(bounds);
                    validate_initial_region(region, bounds)?;
                    validate_initial_evaluations(&options.run)?;
                    let count = options
                        .run
                        .max_evaluations
                        .map_or(options.run.initial_evaluations, |maximum| {
                            maximum.min(options.run.initial_evaluations)
                        });
                    result.initial_sampling_calls = 1;
                    log::info!("Performing initial sampling...");
                    let pool = if let Some(sampler) = &mut callbacks.initial_sampler {
                        sampler.sample(region, count, rng)?
                    } else {
                        uniform_design_box_sampler(region, count, rng)?
                    };
                    crate::regional_pool::validate_sampled_pool(pool.view(), region, count)?;
                    result.initial_proposed_rows = pool.nrows();
                    pool
                }
                _ => unreachable!("historical initialization was handled above"),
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
                return Err(DesignOptError::InvalidInput(
                    "initialization requires at least one distinct design".into(),
                ));
            }
            // Create and check the model before the expensive evaluation, so a factory error or a model that the
            // fitter cannot use costs no evaluation.
            let mut model = factory()?;
            validate_fitter_model(&model, callbacks)?;
            let evaluation_started = Instant::now();
            let measures = evaluate(initial.view())?;
            validate_observations(initial.view(), measures.view(), bounds.dimension(), None)?;
            let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
            let fitting_started = Instant::now();
            fit_workflow(
                &mut model,
                initial.view(),
                measures.view(),
                LearningFitStage {
                    operation: LearningFitOperation::Initial,
                    iteration: None,
                },
                callbacks,
            )?;
            log::info!(
                "Initial model fitted: new evaluations {}; evaluation {} s, fitting {} s",
                initial.nrows(),
                format_general(evaluation_seconds, 3),
                format_general(fitting_started.elapsed().as_secs_f64(), 3)
            );
            result.evaluated_rows = initial.nrows();
            result.evaluator_calls = 1;
            result.model_fits = 1;
            result.design_samples = initial;
            result.measures = measures;
            result.model = Some(model);
        }
    }
    result.evaluation_ledger = append_unique(
        result.evaluation_ledger.view(),
        result.design_samples.view(),
    )?;
    if options.retain_accepted_training_rows {
        refresh_accepted_rows(&mut result)?;
    }
    let outputs = result.measures.ncols();
    strategy.validate(outputs)?;
    let last_requesting = (1..=options.run.iterations)
        .rev()
        .find(|&iteration| strategy.is_scheduled(iteration, outputs));
    for iteration in 1..=options.run.iterations {
        if options
            .run
            .max_evaluations
            .is_some_and(|maximum| result.evaluated_rows >= maximum)
        {
            result.stop_reason = LearningStopReason::EvaluationBudget;
            break;
        }
        if !strategy.is_scheduled(iteration, outputs) {
            log::warn!(
                "No candidate request scheduled. Skipping iteration {}.",
                iteration
            );
            continue;
        }
        log::info!("Starting iteration {}...", iteration);
        // The proposal is the first stage of the round, so its time starts with the round.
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
        let strategy_diagnostics = Rc::new(strategy.snapshot_state());
        let mut proposed = Array2::zeros((0, bounds.dimension()));
        let mut gains = Vec::new();
        for item in &selections {
            validate_workflow_selection(item, bounds)?;
            proposed = append_rows(proposed.view(), item.selection.designs.view())?;
            gains.extend((0..item.selection.designs.nrows()).map(|row| {
                item.selection
                    .acquisition
                    .as_ref()
                    .map(|values| values[row])
            }));
        }
        let distinct = novel_rows(proposed.view(), result.evaluation_ledger.view(), false)?;
        let known_count = proposed.nrows() - distinct.len();
        let mut rows: Vec<usize> = if options.run.allow_repeated_evaluations {
            (0..proposed.nrows()).collect()
        } else {
            distinct
        };
        let novel_count = rows.len();
        let allowance = match options.batch_policy {
            LearningBatchPolicy::ConfiguredBatch => options.run.batch_size,
            LearningBatchPolicy::AllProposals => usize::MAX,
        };
        rows.truncate(options.run.max_evaluations.map_or(allowance, |maximum| {
            allowance.min(maximum - result.evaluated_rows)
        }));
        let designs = proposed.select(Axis(0), &rows);
        let proposal_seconds = round_started.elapsed().as_secs_f64();
        let new_evaluations = designs.nrows();
        let productive = new_evaluations > 0;
        let evaluated_repeats = if options.run.allow_repeated_evaluations {
            designs.nrows()
                - novel_rows(designs.view(), result.evaluation_ledger.view(), false)?.len()
        } else {
            0
        };
        let acquisition = rows.iter().map(|&row| gains[row]).collect();
        let final_update = Some(iteration) == last_requesting
            || options
                .run
                .max_evaluations
                .is_some_and(|maximum| result.evaluated_rows + designs.nrows() >= maximum);
        // Empty rounds copy no unchanged model. Snapshot cadence counts completed model updates.
        let update_number = result.completed_rounds + 1;
        let snapshot = if productive {
            capture_snapshot(current, update_number, final_update, options, callbacks)?
        } else {
            None
        };
        let pending = if productive && snapshot.is_none() && options.snapshot.retain_final {
            capture_snapshot(current, update_number, true, options, callbacks)?
        } else {
            None
        };
        let training_samples_before_update = if productive && options.run.retain_training_snapshots
        {
            current.training_data().map(|data| data.samples.clone())
        } else {
            None
        };
        let training_measures_before_update = if productive && options.run.retain_training_snapshots
        {
            current.training_data().map(|data| data.measures.clone())
        } else {
            None
        };
        add_prediction_work(&mut result.prediction_work, prediction_work.get())?;
        result.proposal_rounds += 1;
        let mut evaluation_seconds = 0.0;
        let mut fitting_seconds = 0.0;
        let observed = if productive {
            let evaluation_started = Instant::now();
            let observed = evaluate(designs.view())?;
            validate_observations(
                designs.view(),
                observed.view(),
                bounds.dimension(),
                Some(outputs),
            )?;
            evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
            result.evaluated_rows += designs.nrows();
            result.evaluator_calls += 1;
            result.evaluation_ledger =
                append_unique(result.evaluation_ledger.view(), designs.view())?;
            result.design_samples = append_rows(result.design_samples.view(), designs.view())?;
            result.measures = append_rows(result.measures.view(), observed.view())?;
            let fitting_started = Instant::now();
            match options.fit_policy {
                LearningFitPolicy::FreshFit => {
                    // The fresh model continues the refit schedule of the current model, so a model with a
                    // search interval can keep its previous hyperparameter selection.
                    let mut model = factory()?;
                    if let Some(previous) = result.model.as_ref() {
                        model.carry_selection_from(previous);
                    }
                    validate_fitter_model(&model, callbacks)?;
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
            fitting_seconds = fitting_started.elapsed().as_secs_f64();
            result.model_fits += 1;
            result.completed_rounds += 1;
            if options.retain_accepted_training_rows {
                refresh_accepted_rows(&mut result)?;
            }
            observed
        } else {
            log::warn!(
                "No new points to evaluate found in iteration {}. {}.",
                iteration,
                if options.stop_without_progress {
                    "Stopping"
                } else {
                    "Continuing"
                }
            );
            Array2::zeros((0, outputs))
        };
        let record = Rc::new(LearningWorkflowIteration {
            iteration,
            selections,
            designs,
            measures: observed,
            acquisition,
            strategy_diagnostics,
            snapshot,
            training_samples_before_update,
            training_measures_before_update,
            prediction_work: prediction_work.get(),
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
        if productive && options.snapshot.retain_final {
            result.final_checkpoint = if record.snapshot.is_some() {
                Some(Rc::clone(&record))
            } else {
                pending.map(|snapshot| Rc::new(checkpoint_record(&record, snapshot)))
            };
        }
        if productive || options.retain_empty_rounds {
            if let Some(sink) = &mut callbacks.trace_sink {
                sink(&record)?;
            }
            if let Some(history) = &mut result.history {
                history.push(record);
            }
        }
        log::info!(
            "Done with iteration {}: new evaluations {}; proposal {} s, evaluation {} s, fitting {} s",
            iteration,
            new_evaluations,
            format_general(proposal_seconds, 3),
            format_general(evaluation_seconds, 3),
            format_general(fitting_seconds, 3)
        );
        if !productive && options.stop_without_progress {
            result.stop_reason = LearningStopReason::NoNovelDesigns;
            break;
        }
    }
    log::info!(
        "Completed {} rounds; {}",
        result.completed_rounds,
        result.stop_reason.as_str()
    );
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Read the accepted finite training rows after fitting. Raw physical observations remain in the ledger and records.
fn refresh_accepted_rows<M: SurrogateModel, P, A>(
    result: &mut LearningWorkflowResult<M, P, A>,
) -> Result<()> {
    let data = result
        .model
        .as_ref()
        .and_then(SurrogateModel::training_data)
        .ok_or_else(crate::protocol::unfitted)?;
    validate_observations(
        data.samples.view(),
        data.measures.view(),
        result.design_samples.ncols(),
        None,
    )?;
    if !data.measures.iter().all(|value| value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "the fitted model must retain only accepted finite response rows".into(),
        ));
    }
    result.design_samples = data.samples.clone();
    result.measures = data.measures.clone();
    Ok(())
}

/// Copy immutable round evidence and attach pending final state without changing a stored or streamed cadence record.
fn checkpoint_record<M, P, A>(
    record: &LearningWorkflowIteration<M, P, A>,
    snapshot: LearningWorkflowSnapshot<M, P>,
) -> LearningWorkflowIteration<M, P, A> {
    LearningWorkflowIteration {
        iteration: record.iteration,
        selections: record.selections.clone(),
        designs: record.designs.clone(),
        measures: record.measures.clone(),
        acquisition: record.acquisition.clone(),
        strategy_diagnostics: Rc::clone(&record.strategy_diagnostics),
        snapshot: Some(snapshot),
        training_samples_before_update: record.training_samples_before_update.clone(),
        training_measures_before_update: record.training_measures_before_update.clone(),
        prediction_work: record.prediction_work,
        skipped_repeated_rows: record.skipped_repeated_rows,
        repeated_evaluation_rows: record.repeated_evaluation_rows,
        truncated_rows: record.truncated_rows,
        evaluated_rows: record.evaluated_rows,
        model_fits: record.model_fits,
        elapsed_seconds: record.elapsed_seconds,
    }
}

/// Validate snapshot providers and scientific controls before external work.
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
        || (!models && callbacks.model_snapshotter.is_some())
        || (policy.mode == LearningSnapshotMode::FullModels
            && (policy.cadence != 1 || !policy.retain_final))
    {
        return Err(DesignOptError::InvalidInput("snapshot mode requires matching independent snapshot providers and a positive cadence; full models require cadence one and final retention".into()));
    }
    Ok(())
}

/// Validate finite designs and paired responses without NaN, with positive widths and an optional stable response width.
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
        || y.iter().any(|v| v.is_nan())
    {
        return Err(DesignOptError::Evaluation("workflow responses must be non-NaN nonempty paired rows with a stable positive output width".into()));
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

/// Let the custom fitter check a new or resumed model before physical work. Without a fitter, every model passes.
fn validate_fitter_model<M, P, A>(
    model: &M,
    callbacks: &mut LearningWorkflowCallbacks<'_, M, P, A>,
) -> Result<()> {
    match &mut callbacks.fitter {
        Some(fitter) => fitter.validate_model(model),
        None => Ok(()),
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
    if iteration != 1
        && !iteration.is_multiple_of(policy.cadence)
        && !(policy.retain_final && final_round)
    {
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

impl<M> LearningAcquisitionView<'_, M> {
    /// Count one prediction request of `rows` query rows. Selected-output requests count as one call.
    fn count(&self, rows: usize) -> Result<()> {
        let mut work = self.work.get();
        add_prediction_work(&mut work, LearningPredictionWork { calls: 1, rows })?;
        self.work.set(work);
        Ok(())
    }
}

/// Every method uses the latent convention of the underlying model, so all view requests agree with `predict`.
/// The selected-output and mean-only methods forward to the model, so its specialized work saving applies.
impl<M: SurrogateModel> PredictionModel for LearningAcquisitionView<'_, M> {
    /// Count the actual batch and return the underlying model's latent prediction convention.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.count(x.nrows())?;
        self.model.predict_latent(x)
    }
    /// Count the actual batch and return the selected outputs of the latent prediction.
    fn predict_selected(&self, x: ArrayView2<'_, f64>, indices: &[usize]) -> Result<Prediction> {
        self.count(x.nrows())?;
        self.model.predict_latent_selected(x, indices)
    }
    /// Count the actual batch and return the selected outputs of the latent prediction.
    fn predict_latent_selected(
        &self,
        x: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.count(x.nrows())?;
        self.model.predict_latent_selected(x, indices)
    }
    /// Count the actual batch and return only the latent means of the selected outputs.
    fn predict_mean_selected(
        &self,
        x: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.count(x.nrows())?;
        self.model.predict_latent_mean_selected(x, indices)
    }
    /// Count the actual batch and return only the latent means of the selected outputs.
    fn predict_latent_mean_selected(
        &self,
        x: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.count(x.nrows())?;
        self.model.predict_latent_mean_selected(x, indices)
    }
    /// Return true: every request of the view uses the latent convention of the model, so the latent and
    /// ordinary means of the view are the same values by the override rule of `predict_latent_mean_selected`.
    fn latent_mean_equals_mean(&self) -> bool {
        true
    }
}

impl<M: SurrogateModel> TrainableModel for LearningAcquisitionView<'_, M> {
    /// Reject mutation of a read-only acquisition view. Immutable request references cannot invoke this method.
    fn fit(&mut self, _x: ArrayView2<'_, f64>, _y: ArrayView2<'_, f64>) -> Result<()> {
        Err(DesignOptError::InvalidInput(
            "the acquisition model view is read-only".into(),
        ))
    }
    /// Return the predictor count of the model.
    fn n_predictors(&self) -> Option<usize> {
        self.model.n_predictors()
    }
}

impl<M: SurrogateModel> SurrogateModel for LearningAcquisitionView<'_, M> {
    /// Borrow the training data of the model without a copy.
    fn training_data(&self) -> Option<&TrainingData> {
        self.model.training_data()
    }
}
