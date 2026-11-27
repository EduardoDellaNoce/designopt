//! Exact typed learning results and independent scientific work counters.
use super::acquisition::selection_result;
use super::classifier::NativeClassifier;
use super::learning_options::stop_reason;
use super::*;

/// Copy native run_options_result without changing unavailable evidence or result signals.
pub(super) fn run_options_result(options: &LearningRunOptions) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("iterations", options.iterations)?;
    result.set_item("initial_evaluations", options.initial_evaluations)?;
    result.set_item("batch_size", options.batch_size)?;
    result.set_item("max_evaluations", options.max_evaluations)?;
    result.set_item(
        "allow_repeated_evaluations",
        options.allow_repeated_evaluations,
    )?;
    result.set_item("retain_history", options.retain_history)?;
    result.set_item(
        "retain_training_snapshots",
        options.retain_training_snapshots,
    )?;
    Ok(result)
}
/// Copy native response_result without changing unavailable evidence or result signals.
pub(super) fn response_result(
    record: ActiveLearningResult<NativeModelState>,
    latch: FailureLatch,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "model",
        record
            .model
            .map(|value| model_to_value(value, latch))
            .transpose()?,
    )?;
    result.set_item("design_samples", record.design_samples.to_value())?;
    result.set_item("measures", record.measures.to_value())?;
    result.set_item("evaluation_ledger", record.evaluation_ledger.to_value())?;
    let history = record
        .history
        .map(|records| {
            let mut history = List::new();
            for record in records {
                let mut item = Record::new();
                item.set_item("iteration", record.iteration)?;
                item.set_item("selection", selection_result(&record.selection)?)?;
                item.set_item("evaluated_measures", record.evaluated_measures.to_value())?;
                item.set_item("evaluated_rows", record.evaluated_rows)?;
                item.set_item("model_fits", record.model_fits)?;
                item.set_item(
                    "training_samples_before_update",
                    record
                        .training_samples_before_update
                        .map(|value| value.to_value()),
                )?;
                item.set_item(
                    "training_measures_before_update",
                    record
                        .training_measures_before_update
                        .map(|value| value.to_value()),
                )?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
                history.append(item)?;
            }
            BridgeResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("completed_rounds", record.completed_rounds)?;
    result.set_item("proposal_rounds", record.proposal_rounds)?;
    result.set_item("stop_reason", stop_reason(record.stop_reason))?;
    result.set_item(
        "effective_options",
        run_options_result(&record.effective_options)?,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}
/// Copy native classifier_result without changing unavailable evidence or result signals.
pub(super) fn classifier_result(
    record: ClassifierActiveLearningResult<NativeClassifier>,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "predicate",
        Value::Object(ObjectCell::new(
            "ClassificationPredicate",
            record.predicate.clone(),
        )),
    )?;
    result.set_item(
        "model",
        record.model.map(super::classifier::classifier_object),
    )?;
    result.set_item("design_samples", record.design_samples.to_value())?;
    result.set_item("measures", record.measures.to_value())?;
    result.set_item("labels", record.labels.to_value())?;
    result.set_item("evaluation_ledger", record.evaluation_ledger.to_value())?;
    let history = record
        .history
        .map(|records| {
            let mut history = List::new();
            for record in records {
                let mut item = Record::new();
                item.set_item("iteration", record.iteration)?;
                item.set_item("evaluated_designs", record.evaluated_designs.to_value())?;
                item.set_item("evaluated_measures", record.evaluated_measures.to_value())?;
                item.set_item("evaluated_labels", record.evaluated_labels.to_value())?;
                item.set_item(
                    "decision_before_update",
                    record.decision_before_update.to_value(),
                )?;
                item.set_item(
                    "candidates",
                    record.candidates.map(|value| value.to_value()),
                )?;
                item.set_item(
                    "candidate_decisions",
                    record.candidate_decisions.map(|value| value.to_value()),
                )?;
                item.set_item("candidate_pools", record.candidate_pools)?;
                item.set_item("predictor_rows", record.predictor_rows)?;
                item.set_item("skipped_known_candidates", record.skipped_known_candidates)?;
                item.set_item("evaluated_rows", record.evaluated_rows)?;
                item.set_item("model_fits", record.model_fits)?;
                item.set_item(
                    "training_samples_before_update",
                    record
                        .training_samples_before_update
                        .map(|value| value.to_value()),
                )?;
                item.set_item(
                    "training_labels_before_update",
                    record
                        .training_labels_before_update
                        .map(|value| value.to_value()),
                )?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
                history.append(item)?;
            }
            BridgeResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("completed_rounds", record.completed_rounds)?;
    // Rounds that passed the budget check and drew a pool; 0 or 1 more than `completed_rounds`.
    result.set_item("proposal_rounds", record.proposal_rounds)?;
    result.set_item("candidate_pools", record.candidate_pools)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("stop_reason", stop_reason(record.stop_reason))?;
    let mut options = run_options_result(&record.effective_options.run)?;
    options.set_item("candidate_count", record.effective_options.candidate_count)?;
    options.set_item(
        "retain_candidates",
        record.effective_options.retain_candidates,
    )?;
    result.set_item("effective_options", options)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}
