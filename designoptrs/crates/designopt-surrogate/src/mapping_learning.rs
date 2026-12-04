//! Preserve optional physical response channels and typed metadata around native response learning.
//!
//! Behavior: [`LearningEvaluation`] holds optional performance and physical-feasibility channels and typed
//! metadata. An absent channel is `None`; a present zero-column matrix stays present. `train_mapping_workflow`
//! passes the channel that `LearningResponseChoice` (or a custom `LearningMeasureSelector`) selects to the
//! shared learning runner and keeps the raw evaluations in the result. Signed infinity marks a rejected
//! design: the model leaves that row out of training, but the physical records and the evaluation ledger
//! keep it. A batch without any finite new selected row cannot make an append update and returns an error.
//!
//! Theory: training responses and physical evidence have different contracts. The model needs finite
//! selected responses; the caller needs every evaluated value, also rejections and unselected channels.
//! Keeping them separate lets one run serve both. A complete channel aggregate needs that channel in every
//! batch, so it stays unavailable when any batch lacks it, and after a resume: a fitted model provides
//! training responses, not the historical physical channels. An empty round has no physical evaluation and
//! never becomes the final checkpoint.
//!
//! ```
//! use designopt_core::DesignBox;
//! use designopt_surrogate::*;
//! use ndarray::{array, ArrayView2};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//! # fn main() -> Result<()> {
//! let bounds = DesignBox::new(array![0.0], array![1.0])?;
//! let mut strategy = ExplorationCandidateStrategy {
//!     mode: ExplorationMode::Distance,
//!     candidate_count: 16,
//!     ..Default::default()
//! };
//! let options = LearningWorkflowOptions {
//!     run: LearningRunOptions { iterations: 1, ..Default::default() },
//!     snapshot: LearningSnapshotPolicy { mode: LearningSnapshotMode::MetricsOnly, ..Default::default() },
//!     ..Default::default()
//! };
//! let result = train_mapping_workflow(
//!     || Ok(LinearSurrogate::default()),
//!     |x: ArrayView2<'_, f64>| LearningEvaluation::new(
//!         Some(x.mapv(|value| 1.0 + 2.0 * value)), None,
//!         Some(format!("evaluated {} designs", x.nrows())),
//!     ),
//!     &bounds,
//!     MappingLearningInitialization::Designs(array![[0.0], [1.0]]),
//!     &mut strategy,
//!     &options,
//!     MappingLearningCallbacks::<LinearSurrogate, (), (), String>::default(),
//!     &mut LearningResponseChoice::Performance,
//!     &mut ChaCha8Rng::seed_from_u64(7),
//! )?;
//! assert_eq!(result.learning.evaluated_rows, 3);
//! assert!(result.performance.is_some());
//! assert!(result.physical_feasibility.is_none());
//! # Ok(()) }
//! ```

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

/// One physical evaluation. Channels use one row per design and may contain signed infinity, but never NaN.
/// Metadata is caller-defined owned state. No Clone, serialization, or thread-safety requirement is imposed on it.
pub struct LearningEvaluation<D = ()> {
    pub performance: Option<Array2<f64>>,
    pub physical_feasibility: Option<Array2<f64>>,
    pub metadata: Option<D>,
}

impl<D> LearningEvaluation<D> {
    /// Construct optional aligned physical channels and optional typed metadata. Both channels may be unavailable.
    /// Present zero-column channels stay present. Reject NaN or disagreeing row counts.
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
    /// Copy both present core mapping channels. Empty core groups are not interpreted as missing data.
    pub fn from_core(response: &MappingResponse, metadata: Option<D>) -> Self {
        Self {
            performance: Some(response.performance_measure().clone()),
            physical_feasibility: Some(response.physical_feasibility_measure().clone()),
            metadata,
        }
    }
    /// Validate channel row counts against the actual physical query batch and reject NaN values.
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

/// Select the physical channel used as response-regression targets. Signed infinity marks rejected training rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningResponseChoice {
    Performance,
    PhysicalFeasibility,
}

/// Transform a complete physical evaluation into the runner's positive-width response matrix without NaN.
/// A classifier adapter may transform signed-infinite responses into finite Boolean-label values here.
pub trait LearningMeasureSelector<D> {
    /// Return one response row per physical design. Signed infinity is valid; NaN and unavailable channels cause errors.
    fn select(&mut self, evaluation: &LearningEvaluation<D>) -> Result<Array2<f64>>;
}

impl<D, F> LearningMeasureSelector<D> for F
where
    F: FnMut(&LearningEvaluation<D>) -> Result<Array2<f64>>,
{
    /// Forward the complete physical channels and metadata to a typed mutable response selector.
    fn select(&mut self, evaluation: &LearningEvaluation<D>) -> Result<Array2<f64>> {
        self(evaluation)
    }
}

impl<D> LearningMeasureSelector<D> for LearningResponseChoice {
    /// Copy the selected present channel. The learning runner rejects NaN and validates stable positive width.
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

/// Mapping-aware initialization. Supplied complete observations do not consume the new physical-evaluation budget.
pub enum MappingLearningInitialization<M, D> {
    Designs(Array2<f64>),
    Observations {
        samples: Array2<f64>,
        evaluation: LearningEvaluation<D>,
    },
    /// Retained selected responses are available, but historical complete physical channels remain unavailable.
    Model(M),
    Sample {
        region: Option<DesignBox>,
    },
}

/// Full physical evaluation associated with one requested round. Empty requested rounds have no fabricated evaluation.
pub struct MappingLearningEvaluationRecord<D> {
    pub iteration: usize,
    pub evaluation: Option<Rc<LearningEvaluation<D>>>,
}

/// A live event exposes the original model/snapshot record together with complete physical channels and metadata.
pub struct MappingLearningEvent<'a, M, P, A, D> {
    pub round: &'a LearningWorkflowIteration<M, P, A>,
    pub evaluation: Option<&'a LearningEvaluation<D>>,
}

/// Stream an enriched completed round without requiring model or metadata cloning.
pub type MappingLearningTraceSink<'a, M, P, A, D> =
    dyn FnMut(&MappingLearningEvent<'_, M, P, A, D>) -> Result<()> + 'a;

/// Base learning collaborators and an optional enriched live trace sink. Base trace sinks remain supported.
pub struct MappingLearningCallbacks<'a, M, P = (), A = (), D = ()> {
    pub learning: LearningWorkflowCallbacks<'a, M, P, A>,
    pub trace_sink: Option<&'a mut MappingLearningTraceSink<'a, M, P, A, D>>,
}

impl<M, P, A, D> Default for MappingLearningCallbacks<'_, M, P, A, D> {
    /// Provide no optional collaborators without imposing defaults on model, metadata, or state types.
    fn default() -> Self {
        Self {
            learning: LearningWorkflowCallbacks::default(),
            trace_sink: None,
        }
    }
}

/// Selected-response learning plus complete optional physical channels and per-round typed metadata.
/// A complete aggregate channel is unavailable if any historical or newly evaluated batch lacked that channel.
pub struct MappingLearningResult<M, P, A, D> {
    /// Label provenance for classifier workflows. Response regression workflows leave this unavailable.
    pub predicate: Option<crate::ClassificationPredicate>,
    pub learning: LearningWorkflowResult<M, P, A>,
    pub initial_evaluation: Option<Rc<LearningEvaluation<D>>>,
    pub performance: Option<Array2<f64>>,
    pub physical_feasibility: Option<Array2<f64>>,
    pub evaluation_history: Option<Vec<MappingLearningEvaluationRecord<D>>>,
    pub final_checkpoint_evaluation: Option<MappingLearningEvaluationRecord<D>>,
}

/// Learn selected responses while preserving full optional physical evaluations and metadata.
/// Physical channels and selected responses accept signed infinity but reject NaN. The model filters rejected regression rows.
/// Supplied observations and fitted-model histories can lie outside narrowed proposal bounds. Newly evaluated designs cannot.
/// Enriched events precede base trace callbacks and retention. History disabling also disables the parallel evaluation history.
/// Returned aggregates include every training observation only when the channel is available for every batch.
/// Borrowed callbacks are consumed as collaborators, not serialized. Their external effects cannot be rolled back after failure.
/// Progress records: the run writes the records of [`train_learning_workflow`] (target `designopt_surrogate::learning_controls`).
#[allow(clippy::too_many_arguments)] // The facade keeps physical response selection distinct from the native learning controls.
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
    // Reborrow collaborators through local closures. Their object lifetimes must not force local event state to outlive this call.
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

/// Internal complete-channel state. A channel cannot become complete again after a missing historical batch.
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
    /// Append complete physical channels in observation order, preserving missingness and present empty groups.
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

/// Concatenate a physical channel only when both observation batches supply it with compatible widths.
fn append_optional(
    old: Option<&Array2<f64>>,
    new: Option<&Array2<f64>>,
) -> Result<Option<Array2<f64>>> {
    match (old, new) {
        (Some(old), Some(new)) => Ok(Some(append_rows(old.view(), new.view())?)),
        _ => Ok(None),
    }
}
