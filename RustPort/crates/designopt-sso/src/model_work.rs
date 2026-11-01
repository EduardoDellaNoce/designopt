//! Count actual model rows with explicit, nested operation limits.
//! A composite evaluator passes the same context to its children. Only leaf callbacks charge rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{error::Error, fmt};

use designopt_core::{DesignEvaluation, DesignEvaluator, DesignOptError};
use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

/// Limit actual model rows in one operation. `None` permits unlimited work.
/// A limit of zero permits empty callbacks, but rejects every nonempty model batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelWorkPolicy {
    /// Maximum admitted leaf-model rows, including nested composite evaluations.
    pub maximum_rows: Option<usize>,
}

/// Separate model-row categories. Each admitted row belongs to exactly one category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkChannel {
    /// Approximate model rows requested by a multi-fidelity evaluator.
    Low,
    /// Detailed model rows requested by a multi-fidelity evaluator.
    High,
    /// Ordinary model rows, including compensation trials.
    Base,
}

/// Actual attempted leaf rows, independent of optional diagnostics.
/// Counts include admitted callbacks that fail. Rejected batches change no counter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ModelWorkSummary {
    /// Sum of all three category counts.
    pub total_rows: usize,
    /// Approximate model rows.
    pub low_rows: usize,
    /// Detailed model rows.
    pub high_rows: usize,
    /// Ordinary model rows.
    pub base_rows: usize,
}

/// A batch rejected before its leaf callback ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelWorkLimitError {
    /// Work already admitted by the operation whose limit rejected this batch.
    pub summary: ModelWorkSummary,
    /// That operation's finite row limit.
    pub maximum_rows: usize,
    /// Size of the rejected leaf batch.
    pub requested_rows: usize,
    /// Zero denotes the enclosing root operation. Higher values denote nested operations.
    pub operation_depth: usize,
}

impl fmt::Display for ModelWorkLimitError {
    /// Describe the rejecting operation and its completed and requested rows.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "model work limit {} rejects {} rows after {} admitted rows at operation depth {}",
            self.maximum_rows, self.requested_rows, self.summary.total_rows, self.operation_depth
        )
    }
}

impl Error for ModelWorkLimitError {}

/// Failure category retained by contextual evaluations.
#[derive(Debug, Clone, PartialEq)]
pub enum EvaluationFailureReason {
    /// A configuration, arithmetic, or model failure from the shared numerical contract.
    Model(DesignOptError),
    /// Ordinary termination because an actual-model-row limit rejected a batch.
    WorkLimit(ModelWorkLimitError),
}

/// Retained partial numerical evidence from one adapter when evaluation stops.
/// Rows index that adapter's input batch. `finalized=false` means more required model work remains.
#[derive(Debug, Clone, Serialize)]
pub struct PartialEvaluation {
    /// Adapter that produced this evidence, such as `multi_fidelity` or `compensation`.
    pub adapter: String,
    /// Input row index of each retained evaluation row.
    pub sample_indices: Vec<usize>,
    /// Actual evaluated deficits. Missing rows are absent, never represented by zero deficits.
    pub evaluation: DesignEvaluation,
    /// Whether each retained row completed the adapter's requested policy.
    pub finalized: Vec<bool>,
}

/// A typed evaluation failure with optional partial evidence from nested adapters.
/// Frames are ordered from the innermost failing adapter to the outermost adapter.
#[derive(Debug, Clone)]
pub struct EvaluationFailure {
    /// Model error or ordinary model-work termination.
    pub reason: EvaluationFailureReason,
    /// Evaluated data retained before failure. Empty means no usable numerical evidence exists.
    pub partial_evidence: Vec<PartialEvaluation>,
}

impl EvaluationFailure {
    /// Return the work-limit details, or `None` for configuration, arithmetic, and callback failures.
    pub fn work_limit(&self) -> Option<&ModelWorkLimitError> {
        match &self.reason {
            EvaluationFailureReason::WorkLimit(limit) => Some(limit),
            EvaluationFailureReason::Model(_) => None,
        }
    }

    /// Convert to the core callback error type. Contextual callers should retain this richer failure instead.
    /// The core trait has no work-limit variant, so conversion keeps a descriptive evaluation error.
    pub fn into_core_error(self) -> DesignOptError {
        match self.reason {
            EvaluationFailureReason::Model(error) => error,
            EvaluationFailureReason::WorkLimit(limit) => {
                DesignOptError::Evaluation(limit.to_string())
            }
        }
    }
}

impl From<DesignOptError> for EvaluationFailure {
    /// Wrap a core error without inventing partial evidence.
    fn from(error: DesignOptError) -> Self {
        Self {
            reason: EvaluationFailureReason::Model(error),
            partial_evidence: Vec::new(),
        }
    }
}

impl fmt::Display for EvaluationFailure {
    /// Describe the original failure; numerical evidence remains available in the public fields.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.reason {
            EvaluationFailureReason::Model(error) => error.fmt(formatter),
            EvaluationFailureReason::WorkLimit(error) => error.fmt(formatter),
        }
    }
}

impl Error for EvaluationFailure {}

/// An adapter result that preserves work-limit termination and evaluated partial data.
pub type EvaluationResult<T> = std::result::Result<T, EvaluationFailure>;

/// An operation's result and unconditional actual-model-row summary.
#[derive(Debug, Clone)]
pub struct ModelWorkOperation<T> {
    /// Completed value, callback failure, or work-limit termination with partial evidence.
    pub result: EvaluationResult<T>,
    /// Rows admitted inside this operation, including nested operations.
    pub model_work: ModelWorkSummary,
}

#[derive(Debug)]
struct ModelWorkLedger {
    policy: ModelWorkPolicy,
    summary: ModelWorkSummary,
}

/// Caller-owned accounting context for one root operation and its nested operations.
/// Pass one context through all composite calls. No global or thread-local state is used.
#[derive(Debug)]
pub struct ModelWorkContext {
    ledgers: Vec<ModelWorkLedger>,
}

impl Default for ModelWorkContext {
    /// Construct an unlimited context with zero actual-model-row counts.
    fn default() -> Self {
        Self::new(ModelWorkPolicy::default())
    }
}

impl ModelWorkContext {
    /// Start a root operation with zero counters and the supplied optional row limit.
    pub fn new(policy: ModelWorkPolicy) -> Self {
        Self {
            ledgers: vec![ModelWorkLedger {
                policy,
                summary: ModelWorkSummary::default(),
            }],
        }
    }

    /// Return all admitted rows since this context was created, including failed callbacks.
    pub fn summary(&self) -> ModelWorkSummary {
        self.ledgers[0].summary
    }

    /// Return the counts of the currently active operation, including its nested leaf calls.
    pub fn current_summary(&self) -> ModelWorkSummary {
        self.ledgers
            .last()
            .expect("a root ledger always exists")
            .summary
    }

    /// Run a nested operation with its own counts and cap, then return both result and counts.
    /// Every leaf batch must satisfy this cap and every enclosing cap before any counter changes.
    /// The operation is removed after success, failure, or panic; enclosing counters persist.
    pub fn with_operation<T>(
        &mut self,
        policy: ModelWorkPolicy,
        operation: impl FnOnce(&mut ModelWorkContext) -> EvaluationResult<T>,
    ) -> ModelWorkOperation<T> {
        self.ledgers.push(ModelWorkLedger {
            policy,
            summary: ModelWorkSummary::default(),
        });
        let scope = OperationScope { context: self };
        let result = operation(scope.context);
        let model_work = scope.context.current_summary();
        drop(scope);
        ModelWorkOperation { result, model_work }
    }

    /// Admit an entire leaf batch against every active cap, then increment every active ledger.
    /// Check innermost caps first. Rejection and counter overflow change no ledger.
    /// Call this method immediately before an actual model callback, never for a composite call.
    pub fn charge(&mut self, rows: usize, channel: WorkChannel) -> EvaluationResult<()> {
        for (depth, ledger) in self.ledgers.iter().enumerate().rev() {
            let total = ledger.summary.total_rows.checked_add(rows).ok_or_else(|| {
                DesignOptError::Numerical("actual model-row counter overflowed".into())
            })?;
            if let Some(maximum) = ledger.policy.maximum_rows
                && total > maximum
            {
                return Err(EvaluationFailure {
                    reason: EvaluationFailureReason::WorkLimit(ModelWorkLimitError {
                        summary: ledger.summary,
                        maximum_rows: maximum,
                        requested_rows: rows,
                        operation_depth: depth,
                    }),
                    partial_evidence: Vec::new(),
                });
            }
        }
        for ledger in &mut self.ledgers {
            ledger.summary.total_rows += rows;
            match channel {
                WorkChannel::Low => ledger.summary.low_rows += rows,
                WorkChannel::High => ledger.summary.high_rows += rows,
                WorkChannel::Base => ledger.summary.base_rows += rows,
            }
        }
        Ok(())
    }

    /// Evaluate a leaf model on finite rows after admitting the entire batch.
    /// Return one result row per input row. Attempted rows remain counted if the callback fails.
    pub fn evaluate_leaf<E: DesignEvaluator + ?Sized>(
        &mut self,
        evaluator: &mut E,
        samples: ArrayView2<'_, f64>,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        validate_samples(samples)?;
        self.charge(samples.nrows(), channel)?;
        let evaluation = evaluator.evaluate(samples)?;
        validate_evaluation_rows(&evaluation, samples.nrows())?;
        Ok(evaluation)
    }
}

struct OperationScope<'a> {
    context: &'a mut ModelWorkContext,
}

impl Drop for OperationScope<'_> {
    /// Remove exactly the nested operation created for this scope, including during panic unwinding.
    fn drop(&mut self) {
        self.context.ledgers.pop();
    }
}

/// Evaluate finite design rows while explicitly passing all enclosing model-work limits.
/// Composite implementations call their children through this trait and never charge logical rows.
pub trait WorkEvaluator {
    /// Return one deficit row per finite input row, or a typed failure with available partial evidence.
    /// Leaf implementations use `channel`. Composites can assign more specific channels to their children.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation>;
}

impl<E: WorkEvaluator + ?Sized> WorkEvaluator for &mut E {
    /// Forward through a borrowed contextual evaluator without adding logical rows to model work.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        (**self).evaluate_with_context(samples, context, channel)
    }
}

impl<E: WorkEvaluator + ?Sized> WorkEvaluator for Box<E> {
    /// Forward through an owned contextual trait object without counting the dispatch layer as model work.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        (**self).evaluate_with_context(samples, context, channel)
    }
}

/// Mark an ordinary core evaluator as a leaf whose requested rows count as actual model work.
/// Do not wrap a composite evaluator here; pass that composite directly through `WorkEvaluator`.
pub struct LeafEvaluator<E> {
    evaluator: E,
}

impl<E> LeafEvaluator<E> {
    /// Own a core evaluator or mutable closure and expose it as an explicitly counted leaf model.
    pub fn new(evaluator: E) -> Self {
        Self { evaluator }
    }

    /// Return an immutable reference to the owned core evaluator and its retained diagnostics.
    pub fn inner(&self) -> &E {
        &self.evaluator
    }

    /// Return a mutable reference to the owned core evaluator for deliberate configuration updates.
    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.evaluator
    }

    /// Consume this accounting marker and return its owned core evaluator.
    pub fn into_inner(self) -> E {
        self.evaluator
    }
}

impl<E: DesignEvaluator> WorkEvaluator for LeafEvaluator<E> {
    /// Admit finite leaf rows against all caps before invoking the core evaluator.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        context.evaluate_leaf(&mut self.evaluator, samples, channel)
    }
}

/// Evaluate one contextual adapter with a fresh root limit and always return its actual-work summary.
/// Reuse `ModelWorkContext` directly when an optimizer operation spans several input batches.
pub fn evaluate_with_work<E: WorkEvaluator + ?Sized>(
    evaluator: &mut E,
    samples: ArrayView2<'_, f64>,
    policy: ModelWorkPolicy,
) -> ModelWorkOperation<DesignEvaluation> {
    let mut context = ModelWorkContext::new(policy);
    let result = evaluator.evaluate_with_context(samples, &mut context, WorkChannel::Base);
    ModelWorkOperation {
        result,
        model_work: context.summary(),
    }
}

/// Reject nonfinite design coordinates before model work or decision callbacks.
pub(crate) fn validate_samples(samples: ArrayView2<'_, f64>) -> designopt_core::Result<()> {
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "design samples must be finite".into(),
        ));
    }
    Ok(())
}

/// Require one returned deficit row per requested input row, without changing deficit signals.
pub(crate) fn validate_evaluation_rows(
    evaluation: &DesignEvaluation,
    rows: usize,
) -> designopt_core::Result<()> {
    if evaluation.n_samples() != rows {
        return Err(DesignOptError::Evaluation(
            "evaluator returned a different sample row count".into(),
        ));
    }
    Ok(())
}
