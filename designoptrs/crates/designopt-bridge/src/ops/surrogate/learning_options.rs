//! Shared native learning controls and exact option names.
use super::*;

/// Apply the native run_option conversion without changing default budgets or status.
pub(super) fn run_option(
    options: &mut LearningRunOptions,
    name: &str,
    value: &Value,
) -> BridgeResult<bool> {
    match name {
        "iterations" => options.iterations = checked_extract(value)?,
        "initial_evaluations" => options.initial_evaluations = checked_extract(value)?,
        "batch_size" => options.batch_size = checked_extract(value)?,
        "max_evaluations" => options.max_evaluations = checked_extract(value)?,
        "allow_repeated_evaluations" => {
            options.allow_repeated_evaluations = checked_extract(value)?
        }
        "retain_history" => options.retain_history = checked_extract(value)?,
        "retain_training_snapshots" => options.retain_training_snapshots = checked_extract(value)?,
        _ => return Ok(false),
    }
    Ok(true)
}
/// Apply the native predicted_region conversion without changing default budgets or status.
pub(super) fn predicted_region(dictionary: &Value) -> BridgeResult<PredictedRegion> {
    let mut result = PredictedRegion {
        output: 0,
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
        inside: true,
        allow_region_fallback: false,
    };
    for (key, value) in dictionary.as_record()? {
        let name = key.clone();
        match name.as_str() {
            "output" => result.output = checked_extract(value)?,
            "lower" => result.lower = checked_extract(value)?,
            "upper" => result.upper = checked_extract(value)?,
            "inside" => result.inside = checked_extract(value)?,
            "allow_region_fallback" => result.allow_region_fallback = checked_extract(value)?,
            _ => {
                return Err(BridgeError::invalid(format!(
                    "unknown predicted-region option: {name}"
                )));
            }
        }
    }
    Ok(result)
}
/// Apply the native stop_reason conversion without changing default budgets or status.
pub(super) fn stop_reason(value: LearningStopReason) -> &'static str {
    match value {
        LearningStopReason::IterationsCompleted => "iterations-completed",
        LearningStopReason::EvaluationBudget => "evaluation-budget",
        LearningStopReason::NoNovelDesigns => "no-novel-designs",
    }
}
