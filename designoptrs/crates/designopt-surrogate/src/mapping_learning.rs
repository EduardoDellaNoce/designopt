//! Response learning that keeps the physical evaluation channels: [`train_mapping_workflow`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::learning::append_rows;
use crate::{
    LearningModelFitter, LearningWorkflowCallbacks, LearningWorkflowInitialization,
    LearningWorkflowIteration, LearningWorkflowOptions, LearningWorkflowResult,
    LearningWorkflowStrategy, SurrogateModel, train_learning_workflow,
};
use designopt_core::{DesignBox, DesignOptError, MappingResponse, Result};
use ndarray::{Array2, ArrayView2};
use rand::RngCore;
use std::{cell::RefCell, rc::Rc};

/// One physical evaluation of a batch of designs: two optional response channels and optional metadata.
///
/// Each channel has one row per design. A channel can hold a signed infinity (a rejected design), but never NaN.
/// `None` means that the evaluator did not provide the channel; a present channel with zero columns stays present.
pub struct LearningEvaluation<D = ()> {
    /// Performance measures, one row per design, or `None` when unavailable.
    pub performance: Option<Array2<f64>>,
    /// Physical feasibility measures, one row per design, or `None` when unavailable.
    pub physical_feasibility: Option<Array2<f64>>,
    /// Caller-defined metadata of the batch. It needs no `Clone`, serialization, or thread safety.
    pub metadata: Option<D>,
}

impl<D> LearningEvaluation<D> {
    /// Create an evaluation. Both channels can be `None`.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Evaluation`] if a channel holds NaN or the two channels differ in row count.
    pub fn new(
        performance: Option<Array2<f64>>,
        physical_feasibility: Option<Array2<f64>>,
        metadata: Option<D>,
    ) -> Result<Self> {
        let rows = performance
            .as_ref()
            .or(physical_feasibility.as_ref())
            .map_or(0, |group| group.nrows());
        let value = Self {
            performance,
            physical_feasibility,
            metadata,
        };
        value.validate(rows)?;
        Ok(value)
    }
    /// Copy both channels of a core mapping response. Both become present, also a channel with zero columns.
    pub fn from_core(response: &MappingResponse, metadata: Option<D>) -> Self {
        Self {
            performance: Some(response.performance_measure().clone()),
            physical_feasibility: Some(response.physical_feasibility_measure().clone()),
            metadata,
        }
    }
    /// Check the evaluation against a batch of `rows` designs.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Evaluation`] if a present channel does not have `rows` rows or holds NaN.
    pub fn validate(&self, rows: usize) -> Result<()> {
        if [&self.performance, &self.physical_feasibility]
            .into_iter()
            .flatten()
            .any(|group| group.nrows() != rows || group.iter().any(|v| v.is_nan()))
        {
            return Err(DesignOptError::Evaluation(
                "physical learning channels must align with queried designs and contain no NaN"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Channel of a [`LearningEvaluation`] that the model learns.
///
/// As a [`LearningMeasureSelector`], it returns a copy of that channel, or [`DesignOptError::Evaluation`] when the
/// evaluation does not provide it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningResponseChoice {
    /// The performance measures.
    Performance,
    /// The physical feasibility measures.
    PhysicalFeasibility,
}

/// Rule that turns a [`LearningEvaluation`] into the responses that the model learns.
///
/// A closure with the signature of [`LearningMeasureSelector::select`] implements this trait. A selector can also
/// transform the responses, for example into labels of 0 or 1 for a classifier.
pub trait LearningMeasureSelector<D> {
    /// Return one response row per design, with the same positive width at every call.
    ///
    /// Signed infinity is valid and marks a rejected design.
    ///
    /// # Errors
    ///
    /// The error that stops the run, for example for an unavailable channel. The run rejects NaN.
    fn select(&mut self, evaluation: &LearningEvaluation<D>) -> Result<Array2<f64>>;
}

impl<D, F> LearningMeasureSelector<D> for F
where
    F: FnMut(&LearningEvaluation<D>) -> Result<Array2<f64>>,
{
    /// Call the closure with the evaluation.
    fn select(&mut self, evaluation: &LearningEvaluation<D>) -> Result<Array2<f64>> {
        self(evaluation)
    }
}

impl<D> LearningMeasureSelector<D> for LearningResponseChoice {
    /// Return a copy of the chosen channel.
    fn select(&mut self, evaluation: &LearningEvaluation<D>) -> Result<Array2<f64>> {
        let channel = match self {
            Self::Performance => &evaluation.performance,
            Self::PhysicalFeasibility => &evaluation.physical_feasibility,
        };
        channel.clone().ok_or_else(|| {
            DesignOptError::Evaluation(
                "the selected physical learning channel is unavailable".into(),
            )
        })
    }
}

/// Start of a [`train_mapping_workflow`] run, as in [`LearningWorkflowInitialization`].
pub enum MappingLearningInitialization<M, D> {
    /// Evaluate these finite designs inside the bounds, after the novelty filter and the evaluation budget.
    Designs(Array2<f64>),
    /// Fit already evaluated designs. They cost no evaluation.
    Observations {
        /// Designs, one row per observation.
        samples: Array2<f64>,
        /// Evaluation of `samples`, with one row per design in each present channel.
        evaluation: LearningEvaluation<D>,
    },
    /// Continue from a fitted model without a fit or an evaluation. The model keeps its selected training
    /// responses but not the channels of its earlier evaluations, so the result has no complete channel.
    Model(M),
    /// Draw [`LearningRunOptions::initial_evaluations`](crate::LearningRunOptions::initial_evaluations) designs
    /// once, capped by the budget, and evaluate the novel ones.
    Sample {
        /// Sampling box, a subset of the bounds. `None` uses the bounds.
        region: Option<DesignBox>,
    },
}

/// Evaluation of one round of a [`train_mapping_workflow`] run.
pub struct MappingLearningEvaluationRecord<D> {
    /// One-based round number.
    pub iteration: usize,
    /// Evaluation of the designs of the round. `None` for a round without a novel design.
    pub evaluation: Option<Rc<LearningEvaluation<D>>>,
}

/// Completed round of a [`train_mapping_workflow`] run, as its trace sink receives it.
pub struct MappingLearningEvent<'a, M, P, A, D> {
    /// Round record of the learning loop, with its snapshot.
    pub round: &'a LearningWorkflowIteration<M, P, A>,
    /// Evaluation of the designs of the round. `None` for a round without a novel design.
    pub evaluation: Option<&'a LearningEvaluation<D>>,
}

/// Receive each completed round with its evaluation. The model and the metadata are borrowed, not copied.
pub type MappingLearningTraceSink<'a, M, P, A, D> =
    dyn FnMut(&MappingLearningEvent<'_, M, P, A, D>) -> Result<()> + 'a;

/// Optional collaborators of [`train_mapping_workflow`].
pub struct MappingLearningCallbacks<'a, M, P = (), A = (), D = ()> {
    /// Collaborators of the learning loop ([`LearningWorkflowCallbacks`]). Its trace sink receives each round after
    /// `trace_sink`.
    pub learning: LearningWorkflowCallbacks<'a, M, P, A>,
    /// Receiver of each completed round with its evaluation. `None` sets no receiver.
    pub trace_sink: Option<&'a mut MappingLearningTraceSink<'a, M, P, A, D>>,
}

impl<M, P, A, D> Default for MappingLearningCallbacks<'_, M, P, A, D> {
    /// Set no collaborator. The model, metadata, and state types need no `Default`.
    fn default() -> Self {
        Self {
            learning: LearningWorkflowCallbacks::default(),
            trace_sink: None,
        }
    }
}

/// Result of [`train_mapping_workflow`]: the learning result and the evaluations of every batch.
pub struct MappingLearningResult<M, P, A, D> {
    /// Response channel and limits that produced the labels of a classifier run
    /// ([`train_classifier_workflow`](crate::train_classifier_workflow)). `None` for response regression.
    pub predicate: Option<crate::ClassificationPredicate>,
    /// Result of the learning loop, with the selected responses.
    pub learning: LearningWorkflowResult<M, P, A>,
    /// Evaluation of the initial designs, or the supplied observations. `None` for a resumed model.
    pub initial_evaluation: Option<Rc<LearningEvaluation<D>>>,
    /// Performance measures of every evaluated batch, in observation order. `None` when a batch lacked the
    /// channel or the run resumed a model.
    pub performance: Option<Array2<f64>>,
    /// Physical feasibility measures of every evaluated batch, in observation order, under the condition of
    /// `performance`.
    pub physical_feasibility: Option<Array2<f64>>,
    /// One record per kept round, aligned with the learning history. `None` when
    /// [`LearningRunOptions::retain_history`](crate::LearningRunOptions::retain_history) is false.
    pub evaluation_history: Option<Vec<MappingLearningEvaluationRecord<D>>>,
    /// Evaluation of the round of the learning final checkpoint. `None` without that checkpoint.
    pub final_checkpoint_evaluation: Option<MappingLearningEvaluationRecord<D>>,
}

/// Run [`train_learning_workflow`] on one channel of a physical evaluation, and keep every evaluated channel.
///
/// `evaluate` returns a [`LearningEvaluation`] with optional performance and physical-feasibility channels and
/// optional metadata. `selector` picks the responses that the model learns, for example a
/// [`LearningResponseChoice`]. The model needs finite selected responses, but the caller needs every evaluated
/// value, also rejected designs and unselected channels. This function keeps the two apart, so one run serves both:
/// the learning loop fits the selected responses, and the result keeps the raw evaluations.
///
/// A signed infinity marks a rejected design: the model leaves that row out of training, but the evaluation
/// records and the evaluation ledger keep it. A batch without a finite selected row cannot make an append
/// update, which is an error. A complete channel of the result needs that channel in every batch. It stays `None`
/// when a batch lacks the channel, and after a resumed model, because a fitted model holds training responses
/// but not the channels of its earlier evaluations. Supplied observations and the rows of a resumed model can lie
/// outside `bounds`; new designs cannot. A round without a novel design has no evaluation and never becomes the
/// final checkpoint.
///
/// `callbacks.trace_sink` receives each round before the trace sink of the learning loop. The callbacks are
/// borrowed and not serialized, and their side effects cannot be undone after an error. The run writes the
/// progress records of [`train_learning_workflow`] (target `designopt_surrogate::learning_controls`).
///
/// # Errors
///
/// [`DesignOptError::Evaluation`] if an evaluation holds NaN, does not match its batch, or lacks the selected
/// channel. The other errors of [`train_learning_workflow`], and the errors of `evaluate` and `selector`.
///
/// # Examples
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_surrogate::*;
/// use ndarray::{array, ArrayView2};
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// # fn main() -> Result<()> {
/// let bounds = DesignBox::new(array![0.0], array![1.0])?;
/// let mut strategy = ExplorationCandidateStrategy {
///     mode: ExplorationMode::Distance,
///     candidate_count: 16,
///     ..Default::default()
/// };
/// let options = LearningWorkflowOptions {
///     run: LearningRunOptions { iterations: 1, ..Default::default() },
///     snapshot: LearningSnapshotPolicy { mode: LearningSnapshotMode::MetricsOnly, ..Default::default() },
///     ..Default::default()
/// };
/// let result = train_mapping_workflow(
///     || Ok(LinearSurrogate::default()),
///     |x: ArrayView2<'_, f64>| LearningEvaluation::new(
///         Some(x.mapv(|value| 1.0 + 2.0 * value)), None,
///         Some(format!("evaluated {} designs", x.nrows())),
///     ),
///     &bounds,
///     MappingLearningInitialization::Designs(array![[0.0], [1.0]]),
///     &mut strategy,
///     &options,
///     MappingLearningCallbacks::<LinearSurrogate, (), (), String>::default(),
///     &mut LearningResponseChoice::Performance,
///     &mut ChaCha8Rng::seed_from_u64(7),
/// )?;
/// assert_eq!(result.learning.evaluated_rows, 3);
/// assert!(result.performance.is_some());
/// assert!(result.physical_feasibility.is_none());
/// # Ok(()) }
/// ```
#[allow(clippy::too_many_arguments)] // The facade keeps physical response selection distinct from the learning controls.
pub fn train_mapping_workflow<'a, M, F, E, S, P, D, Q>(
    factory: F,
    mut evaluate: E,
    bounds: &DesignBox,
    initialization: MappingLearningInitialization<M, D>,
    strategy: &mut S,
    options: &LearningWorkflowOptions,
    callbacks: MappingLearningCallbacks<'a, M, P, S::RoundState, D>,
    selector: &mut Q,
    rng: &mut dyn RngCore,
) -> Result<MappingLearningResult<M, P, S::RoundState, D>>
where
    M: SurrogateModel,
    F: FnMut() -> Result<M>,
    E: FnMut(ArrayView2<'_, f64>) -> Result<LearningEvaluation<D>>,
    S: LearningWorkflowStrategy + ?Sized,
    Q: LearningMeasureSelector<D> + ?Sized,
{
    let mut accumulator = MappingAccumulator {
        initial: None,
        pending: None,
        performance: None,
        physical: None,
        initialized_history: false,
        records: options.run.retain_history.then(Vec::new),
        checkpoint: None,
    };
    let (native_initialization, physical_initialization) = match initialization {
        MappingLearningInitialization::Designs(samples) => {
            (LearningWorkflowInitialization::Designs(samples), true)
        }
        MappingLearningInitialization::Sample { region } => {
            (LearningWorkflowInitialization::Sample { region }, true)
        }
        MappingLearningInitialization::Model(model) => {
            accumulator.initialized_history = true;
            (LearningWorkflowInitialization::Model(model), false)
        }
        MappingLearningInitialization::Observations {
            samples,
            evaluation,
        } => {
            evaluation.validate(samples.nrows())?;
            let measures = selector.select(&evaluation)?;
            accumulator.append_channels(&evaluation)?;
            accumulator.initial = Some(Rc::new(evaluation));
            (
                LearningWorkflowInitialization::Observations { samples, measures },
                false,
            )
        }
    };
    let accumulator = RefCell::new(accumulator);
    let mut selected_evaluator = |samples: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        let evaluation = evaluate(samples)?;
        evaluation.validate(samples.nrows())?;
        let measures = selector.select(&evaluation)?;
        let mut state = accumulator.borrow_mut();
        state.append_channels(&evaluation)?;
        let evaluation = Rc::new(evaluation);
        if physical_initialization && state.initial.is_none() {
            state.initial = Some(evaluation);
        } else if state.pending.replace(evaluation).is_some() {
            return Err(DesignOptError::Evaluation(
                "a physical learning batch was not associated with its round".into(),
            ));
        }
        Ok(measures)
    };
    let MappingLearningCallbacks {
        learning,
        mut trace_sink,
    } = callbacks;
    let LearningWorkflowCallbacks {
        mut initial_sampler,
        mut fitter,
        mut parameter_snapshotter,
        mut model_snapshotter,
        trace_sink: mut base_sink,
    } = learning;
    // Reborrow the collaborators through local closures, so their lifetimes do not bind the local event state.
    let mut sampler_proxy = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        if let Some(sampler) = &mut initial_sampler {
            sampler.sample(bounds, count, rng)
        } else {
            crate::uniform_design_box_sampler(bounds, count, rng)
        }
    };
    let parameter_requested = parameter_snapshotter.is_some();
    let model_requested = model_snapshotter.is_some();
    let mut parameter_proxy = |model: &M| {
        parameter_snapshotter.as_mut().ok_or_else(|| {
            DesignOptError::InvalidInput("parameter snapshot provider missing".into())
        })?(model)
    };
    let mut model_proxy =
        |model: &M| {
            model_snapshotter.as_mut().ok_or_else(|| {
                DesignOptError::InvalidInput("model snapshot provider missing".into())
            })?(model)
        };
    let mut enriched_sink = |round: &LearningWorkflowIteration<M, P, S::RoundState>| -> Result<()> {
        let evaluation = accumulator.borrow_mut().pending.take();
        if round.designs.nrows() > 0 && evaluation.is_none() {
            return Err(DesignOptError::Evaluation(
                "physical learning evidence is missing for an evaluated round".into(),
            ));
        }
        let event = MappingLearningEvent {
            round,
            evaluation: evaluation.as_deref(),
        };
        if let Some(sink) = &mut trace_sink {
            sink(&event)?;
        }
        if let Some(sink) = &mut base_sink {
            sink(round)?;
        }
        let mut state = accumulator.borrow_mut();
        if options.snapshot.retain_final && round.designs.nrows() > 0 {
            state.checkpoint = Some(MappingLearningEvaluationRecord {
                iteration: round.iteration,
                evaluation: evaluation.as_ref().map(Rc::clone),
            });
        }
        if let Some(records) = &mut state.records {
            records.push(MappingLearningEvaluationRecord {
                iteration: round.iteration,
                evaluation,
            });
        }
        Ok(())
    };
    let mut collaborators = LearningWorkflowCallbacks {
        initial_sampler: Some(&mut sampler_proxy),
        // A reborrow, not a closure proxy, so the runner also reaches the fitter's `validate_model`.
        // Without a fitter, the runner's default dispatch updates or fits the model.
        fitter: fitter
            .as_mut()
            .map(|value| &mut **value as &mut dyn LearningModelFitter<M>),
        parameter_snapshotter: if parameter_requested {
            Some(&mut parameter_proxy)
        } else {
            None
        },
        model_snapshotter: if model_requested {
            Some(&mut model_proxy)
        } else {
            None
        },
        trace_sink: Some(&mut enriched_sink),
    };
    let learning = train_learning_workflow(
        factory,
        &mut selected_evaluator,
        bounds,
        native_initialization,
        strategy,
        options,
        &mut collaborators,
        rng,
    )?;
    let mut state = accumulator.into_inner();
    if learning.final_checkpoint.is_none() {
        state.checkpoint = None;
    }
    if let Some(checkpoint) = &learning.final_checkpoint
        && state
            .checkpoint
            .as_ref()
            .is_none_or(|record| record.iteration != checkpoint.iteration)
    {
        return Err(DesignOptError::Evaluation(
            "physical evidence is missing for the productive final checkpoint".into(),
        ));
    }
    Ok(MappingLearningResult {
        predicate: None,
        learning,
        initial_evaluation: state.initial,
        performance: state.performance,
        physical_feasibility: state.physical,
        evaluation_history: state.records,
        final_checkpoint_evaluation: state.checkpoint,
    })
}

/// Accumulated channels of a run. A channel cannot become complete again after a batch without it.
struct MappingAccumulator<D> {
    initial: Option<Rc<LearningEvaluation<D>>>,
    pending: Option<Rc<LearningEvaluation<D>>>,
    performance: Option<Array2<f64>>,
    physical: Option<Array2<f64>>,
    initialized_history: bool,
    records: Option<Vec<MappingLearningEvaluationRecord<D>>>,
    checkpoint: Option<MappingLearningEvaluationRecord<D>>,
}

impl<D> MappingAccumulator<D> {
    /// Append the channels of one evaluation in observation order. A missing channel stays missing.
    fn append_channels(&mut self, evaluation: &LearningEvaluation<D>) -> Result<()> {
        if !self.initialized_history {
            self.performance = evaluation.performance.clone();
            self.physical = evaluation.physical_feasibility.clone();
            self.initialized_history = true;
        } else {
            self.performance =
                append_optional(self.performance.as_ref(), evaluation.performance.as_ref())?;
            self.physical = append_optional(
                self.physical.as_ref(),
                evaluation.physical_feasibility.as_ref(),
            )?;
        }
        Ok(())
    }
}

/// Concatenate a channel when both batches supply it; otherwise return `None`. Widths must agree.
fn append_optional(
    old: Option<&Array2<f64>>,
    new: Option<&Array2<f64>>,
) -> Result<Option<Array2<f64>>> {
    match (old, new) {
        (Some(old), Some(new)) => Ok(Some(append_rows(old.view(), new.view())?)),
        _ => Ok(None),
    }
}
