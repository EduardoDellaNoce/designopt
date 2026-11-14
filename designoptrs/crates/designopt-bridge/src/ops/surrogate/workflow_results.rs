//! Exact typed lifecycle records, snapshots, and actual work evidence.
use super::acquisition::selection_result;
use super::learning_options::stop_reason;
use super::learning_results::run_options_result;
use super::*;

/// Copy native options_result without inferring missing work or snapshot data.
pub(super) fn options_result(options: &LearningWorkflowOptions) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("run", run_options_result(&options.run)?)?;
    result.set_item(
        "fit_policy",
        match options.fit_policy {
            LearningFitPolicy::FreshFit => "fresh-fit",
            LearningFitPolicy::AppendUpdate => "append-update",
        },
    )?;
    result.set_item(
        "batch_policy",
        match options.batch_policy {
            LearningBatchPolicy::ConfiguredBatch => "configured-batch",
            LearningBatchPolicy::AllProposals => "all-proposals",
        },
    )?;
    result.set_item("retain_empty_rounds", options.retain_empty_rounds)?;
    result.set_item("stop_without_progress", options.stop_without_progress)?;
    result.set_item(
        "retain_accepted_training_rows",
        options.retain_accepted_training_rows,
    )?;
    let mut snapshot = Record::new();
    snapshot.set_item(
        "mode",
        match options.snapshot.mode {
            LearningSnapshotMode::MetricsOnly => "metrics-only",
            LearningSnapshotMode::Parameters => "parameters",
            LearningSnapshotMode::Checkpoints => "checkpoints",
            LearningSnapshotMode::FullModels => "full-models",
        },
    )?;
    snapshot.set_item("cadence", options.snapshot.cadence)?;
    snapshot.set_item("retain_final", options.snapshot.retain_final)?;
    result.set_item("snapshot", snapshot)?;
    Ok(result)
}
/// Copy native prediction_work without inferring missing work or snapshot data.
pub(super) fn prediction_work(record: LearningPredictionWork) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("calls", record.calls)?;
    result.set_item("rows", record.rows)?;
    Ok(result)
}
/// Copy native workflow_selection without inferring missing work or snapshot data.
pub(super) fn workflow_selection(record: &LearningWorkflowSelection) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("selection", selection_result(&record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record
            .is_in_requested_region
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    let evidence = record
        .evidence
        .as_ref()
        .map(|evidence| {
            let mut result = Record::new();
            let (kind, details) = match evidence {
                LearningSamplingEvidence::TwoRay(value) => (
                    "two-ray",
                    super::surrogate_sampling::line_diagnostics(value)?,
                ),
                LearningSamplingEvidence::RegionalPool(value) => (
                    "regional-pool",
                    super::surrogate_sampling::pool_diagnostics(value)?,
                ),
                LearningSamplingEvidence::Optimal(value) => (
                    "optimal",
                    super::surrogate_optimal_sampling::diagnostics_result(value)?,
                ),
            };
            result.set_item("kind", kind)?;
            result.set_item("diagnostics", details)?;
            BridgeResult::Ok(result)
        })
        .transpose()?;
    result.set_item("evidence", evidence)?;
    Ok(result)
}
/// Build the snapshot record of one retained model. Both history conversions use this rule.
fn model_snapshot<M: WorkflowModel>(model: M, latch: FailureLatch) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("kind", "model")?;
    result.set_item("parameters", Value::None)?;
    result.set_item("model", model_to_value(model, latch)?)?;
    Ok(result)
}
/// Convert an owned iteration record. A retained model snapshot moves into its object without a copy.
///
/// The record is first converted by `iteration_with_state` without its model snapshot, which gives
/// None at the `snapshot` position. That position then receives the record that `model_snapshot` builds
/// from the moved model. The result equals `iteration_with_state` on the same record.
fn owned_iteration_with_state<M: WorkflowModel, A>(
    mut record: LearningWorkflowIteration<M, Value, A>,
    latch: FailureLatch,
    state_result: &impl Fn(&A) -> BridgeResult<Value>,
) -> BridgeResult<Record> {
    let model = match record.snapshot.take() {
        Some(LearningWorkflowSnapshot::Model(model)) => Some(model),
        other => {
            record.snapshot = other;
            None
        }
    };
    let mut result = iteration_with_state(&record, latch.clone(), state_result)?;
    if let Some(model) = model {
        result.set_item("snapshot", model_snapshot(*model, latch)?)?;
    }
    Ok(result)
}
/// Convert one shared history record. Move it when this is its last reference; copy it otherwise.
/// A trace sink can still hold a reference, so both cases give the same converted record.
fn shared_iteration_with_state<M: WorkflowModel, A>(
    record: std::rc::Rc<LearningWorkflowIteration<M, Value, A>>,
    latch: FailureLatch,
    state_result: &impl Fn(&A) -> BridgeResult<Value>,
) -> BridgeResult<Record> {
    match std::rc::Rc::try_unwrap(record) {
        Ok(record) => owned_iteration_with_state(record, latch, state_result),
        Err(shared) => iteration_with_state(&shared, latch, state_result),
    }
}
/// Copy native iteration_with_state without inferring missing work or snapshot data.
pub(super) fn iteration_with_state<M: WorkflowModel, A>(
    record: &LearningWorkflowIteration<M, Value, A>,
    latch: FailureLatch,
    state_result: &impl Fn(&A) -> BridgeResult<Value>,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("iteration", record.iteration)?;
    let mut selections = List::new();
    for selected in &record.selections {
        selections.append(workflow_selection(selected)?)?;
    }
    result.set_item("selections", selections)?;
    result.set_item("designs", record.designs.to_value())?;
    result.set_item("measures", record.measures.to_value())?;
    result.set_item("acquisition", &record.acquisition)?;
    result.set_item(
        "strategy_diagnostics",
        state_result(&record.strategy_diagnostics)?,
    )?;
    let snapshot = record
        .snapshot
        .as_ref()
        .map(|snapshot| {
            let mut result = Record::new();
            match snapshot {
                LearningWorkflowSnapshot::Parameters(parameters) => {
                    result.set_item("kind", "parameters")?;
                    result.set_item("parameters", parameters.to_value())?;
                    result.set_item("model", Value::None)?;
                }
                LearningWorkflowSnapshot::Model(model) => {
                    result = model_snapshot(model.as_ref().copied()?, latch.clone())?;
                }
            }
            BridgeResult::Ok(result)
        })
        .transpose()?;
    result.set_item("snapshot", snapshot)?;
    result.set_item(
        "training_samples_before_update",
        record
            .training_samples_before_update
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    result.set_item(
        "training_measures_before_update",
        record
            .training_measures_before_update
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    result.set_item("prediction_work", prediction_work(record.prediction_work)?)?;
    result.set_item("skipped_repeated_rows", record.skipped_repeated_rows)?;
    result.set_item("repeated_evaluation_rows", record.repeated_evaluation_rows)?;
    result.set_item("truncated_rows", record.truncated_rows)?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}
/// Copy native workflow_with_state without inferring missing work or snapshot data.
pub(super) fn workflow_with_state<M: WorkflowModel, A>(
    record: LearningWorkflowResult<M, Value, A>,
    latch: FailureLatch,
    state_result: &impl Fn(&A) -> BridgeResult<Value>,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "model",
        record
            .model
            .map(|model| model_to_value(model, latch.clone()))
            .transpose()?,
    )?;
    result.set_item("design_samples", record.design_samples.to_value())?;
    result.set_item("measures", record.measures.to_value())?;
    result.set_item("evaluation_ledger", record.evaluation_ledger.to_value())?;
    let history = record
        .history
        .map(|records| {
            let mut result = List::new();
            for record in records {
                result.append(shared_iteration_with_state(
                    record,
                    latch.clone(),
                    state_result,
                )?)?;
            }
            BridgeResult::Ok(result)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item(
        "final_checkpoint",
        record
            .final_checkpoint
            .map(|record| shared_iteration_with_state(record, latch.clone(), state_result))
            .transpose()?,
    )?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("evaluator_calls", record.evaluator_calls)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("completed_rounds", record.completed_rounds)?;
    result.set_item("proposal_rounds", record.proposal_rounds)?;
    result.set_item("prediction_work", prediction_work(record.prediction_work)?)?;
    result.set_item("initial_sampling_calls", record.initial_sampling_calls)?;
    result.set_item("initial_proposed_rows", record.initial_proposed_rows)?;
    result.set_item("stop_reason", stop_reason(record.stop_reason))?;
    result.set_item(
        "effective_options",
        options_result(&record.effective_options)?,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}
