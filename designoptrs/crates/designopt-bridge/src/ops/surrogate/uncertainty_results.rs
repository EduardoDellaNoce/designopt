//! Exact finite-sample uncertainty validation records.
use super::*;
use designopt_core::{DeficitConversionPolicy, DeficitScoringPolicy};

/// Copy conversion_result without changing unavailable evidence or policy names.
pub(super) fn conversion_result(policy: &DeficitConversionPolicy) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "lower_limit",
        policy.lower_limit.as_ref().map(|value| value.to_value()),
    )?;
    result.set_item(
        "upper_limit",
        policy.upper_limit.as_ref().map(|value| value.to_value()),
    )?;
    result.set_item(
        "normalization_factor",
        policy
            .normalization_factor
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    result.set_item(
        "weight",
        policy.weight.as_ref().map(|value| value.to_value()),
    )?;
    result.set_item(
        "weight_lower_limit",
        policy
            .weight_lower_limit
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    result.set_item(
        "weight_upper_limit",
        policy
            .weight_upper_limit
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    result.set_item("normalize_with_measure", policy.normalize_with_measure)?;
    Ok(result)
}
/// Copy scoring_result without changing unavailable evidence or policy names.
pub(super) fn scoring_result(policy: &DeficitScoringPolicy) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("good", policy.good.as_str())?;
    result.set_item("bad", policy.bad.as_str())?;
    Ok(result)
}
/// Copy validation_status without changing unavailable evidence or policy names.
pub(super) fn validation_status(value: UncertaintyValidationStatus) -> &'static str {
    match value {
        UncertaintyValidationStatus::ObservedErrors => "observed-errors",
        UncertaintyValidationStatus::NoErrorsObserved => "no-errors-observed",
    }
}
/// Copy complete native finite-sample evidence, preserving unchecked NaN and unavailable labels.
pub(super) fn threshold_result(record: UncertaintyThresholdResult) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("threshold", record.threshold)?;
    result.set_item("predicted_measures", record.predicted_measures.to_value())?;
    result.set_item("evaluated_score", record.evaluated_score.to_value())?;
    result.set_item("predicted_score", record.predicted_score.to_value())?;
    result.set_item("evaluated_label", record.evaluated_label.to_value())?;
    result.set_item("predicted_label", record.predicted_label.to_value())?;
    result.set_item("is_misclassified", record.is_misclassified.to_value())?;
    result.set_item("status", validation_status(record.status))?;
    result.set_item("tested_rows", record.tested_rows)?;
    result.set_item("error_count", record.error_count)?;
    result.set_item(
        "tested_absolute_score_range",
        record.tested_absolute_score_range,
    )?;
    result.set_item(
        "frozen_conversion_policy",
        conversion_result(&record.frozen_conversion_policy)?,
    )?;
    result.set_item("scoring_policy", scoring_result(&record.scoring_policy)?)?;
    Ok(result)
}

/// Copy complete native finite-sample evidence, preserving unchecked NaN and unavailable labels.
pub(super) fn search_result(record: UncertaintyScoreSearchResult) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "sampling_box",
        Value::Object(ObjectCell::new("DesignBox", record.sampling_box.clone())),
    )?;
    result.set_item("threshold", record.threshold)?;
    result.set_item("nearest_error_score", record.nearest_error_score)?;
    result.set_item("status", validation_status(record.status))?;
    result.set_item("candidate_designs", record.candidate_designs.to_value())?;
    result.set_item("predicted_measures", record.predicted_measures.to_value())?;
    result.set_item("predicted_score", record.predicted_score.to_value())?;
    result.set_item("predicted_label", record.predicted_label.to_value())?;
    result.set_item("evaluated_score", record.evaluated_score.to_value())?;
    result.set_item("evaluated_label", record.evaluated_label)?;
    result.set_item("checked_indices", record.checked_indices)?;
    result.set_item("score_strata", record.score_strata.to_value())?;
    result.set_item("tested_rows", record.tested_rows)?;
    result.set_item("error_count", record.error_count)?;
    result.set_item(
        "tested_absolute_score_range",
        record.tested_absolute_score_range,
    )?;
    result.set_item(
        "frozen_conversion_policy",
        conversion_result(&record.frozen_conversion_policy)?,
    )?;
    let history = record
        .history
        .map(|records| {
            let mut history = List::new();
            for record in records {
                let mut item = Record::new();
                item.set_item("iteration", record.iteration)?;
                item.set_item("checked_indices", record.checked_indices)?;
                item.set_item("evaluated_samples", record.evaluated_samples.to_value())?;
                item.set_item("evaluated_measures", record.evaluated_measures.to_value())?;
                item.set_item(
                    "performance",
                    record.performance.map(|values| values.to_value()),
                )?;
                item.set_item(
                    "physical_feasibility",
                    record.physical_feasibility.map(|values| values.to_value()),
                )?;
                item.set_item("predicted_deficit", record.predicted_deficit.to_value())?;
                item.set_item("predicted_score", record.predicted_score.to_value())?;
                item.set_item("evaluated_score", record.evaluated_score.to_value())?;
                item.set_item("predicted_label", record.predicted_label.to_value())?;
                item.set_item("evaluated_label", record.evaluated_label.to_value())?;
                history.append(item)?;
            }
            BridgeResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item("scoring_policy", scoring_result(&record.scoring_policy)?)?;
    result.set_item(
        "deficit_weight",
        record.deficit_weight.map(|values| values.to_value()),
    )?;
    result.set_item("custom_score_good", record.custom_score_good)?;
    result.set_item("custom_score_bad", record.custom_score_bad)?;
    result.set_item("candidate_count", record.candidate_count)?;
    result.set_item("evaluation_budget", record.evaluation_budget)?;
    result.set_item("evaluation_batch_size", record.evaluation_batch_size)?;
    // The generator state keeps the serde form {seed, stream, word_pos} of the other families.
    let state = record
        .initial_rng_state
        .as_ref()
        .map(crate::ops::evidence::to_value)
        .transpose()?;
    result.set_item("initial_rng_state", state.unwrap_or(Value::None))?;
    Ok(result)
}
