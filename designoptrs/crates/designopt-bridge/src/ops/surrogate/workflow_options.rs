//! Exact native lifecycle and strategy option contracts.
use super::learning_options::{predicted_region, run_option};
use super::*;
pub(super) struct StrategySettings {
    pub(super) candidate_count: Option<usize>,
    pub(super) retain_candidates: bool,
    pub(super) region: Option<PredictedRegion>,
    pub(super) individual_limit_cadence: IndividualLimitCadence,
    pub(super) exploration_cadence: Option<usize>,
    pub(super) exploration_factor: f64,
    /// Preset of the default regional selectors of a scheduled top-down run. None keeps the native default.
    pub(super) model_type: Option<TopDownModelType>,
}

/// Parse workflow_options with unchanged lifecycle defaults and explicit applicability checks.
pub(super) fn workflow_options(
    dictionary: Option<&Value>,
) -> BridgeResult<LearningWorkflowOptions> {
    workflow_options_from(LearningWorkflowOptions::default(), dictionary)
}
/// Parse workflow_options_from with unchanged lifecycle defaults and explicit applicability checks.
pub(super) fn workflow_options_from(
    mut options: LearningWorkflowOptions,
    dictionary: Option<&Value>,
) -> BridgeResult<LearningWorkflowOptions> {
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "run" => {
                    for (key, value) in value.as_record()? {
                        let name = key.clone();
                        if !run_option(&mut options.run, &name, value)? {
                            return Err(BridgeError::invalid(format!(
                                "unknown workflow run option: {name}"
                            )));
                        }
                    }
                }
                "fit_policy" => {
                    options.fit_policy = match designopt_core::choice!(
                        checked_extract::<String>(value)?.as_str(),
                        ["fresh-fit", "append-update"]
                    ) {
                        Some("fresh-fit") => LearningFitPolicy::FreshFit,
                        Some("append-update") => LearningFitPolicy::AppendUpdate,
                        _ => {
                            return Err(BridgeError::invalid(
                                "fit_policy must be fresh_fit or append_update",
                            ));
                        }
                    }
                }
                "batch_policy" => {
                    options.batch_policy = match designopt_core::choice!(
                        checked_extract::<String>(value)?.as_str(),
                        ["configured-batch", "all-proposals"]
                    ) {
                        Some("configured-batch") => LearningBatchPolicy::ConfiguredBatch,
                        Some("all-proposals") => LearningBatchPolicy::AllProposals,
                        _ => {
                            return Err(BridgeError::invalid(
                                "batch_policy must be configured_batch or all_proposals",
                            ));
                        }
                    }
                }
                "retain_empty_rounds" => options.retain_empty_rounds = checked_extract(value)?,
                "stop_without_progress" => options.stop_without_progress = checked_extract(value)?,
                "retain_accepted_training_rows" => {
                    options.retain_accepted_training_rows = checked_extract(value)?
                }
                "snapshot" => {
                    for (key, value) in value.as_record()? {
                        let name = key.clone();
                        match name.as_str() {
                            "mode" => {
                                options.snapshot.mode = match checked_extract::<String>(value)?
                                    .as_str()
                                {
                                    "metrics-only" => LearningSnapshotMode::MetricsOnly,
                                    "parameters" => LearningSnapshotMode::Parameters,
                                    "checkpoints" => LearningSnapshotMode::Checkpoints,
                                    "full-models" => LearningSnapshotMode::FullModels,
                                    _ => {
                                        return Err(BridgeError::invalid(
                                            "snapshot mode must be metrics_only, parameters, checkpoints, or full_models",
                                        ));
                                    }
                                }
                            }
                            "cadence" => options.snapshot.cadence = checked_extract(value)?,
                            "retain_final" => {
                                options.snapshot.retain_final = checked_extract(value)?
                            }
                            _ => {
                                return Err(BridgeError::invalid(format!(
                                    "unknown workflow snapshot option: {name}"
                                )));
                            }
                        }
                    }
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown learning workflow option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}
/// Parse strategy_options with unchanged lifecycle defaults and explicit applicability checks.
pub(super) fn strategy_options(
    strategy: &str,
    dictionary: Option<&Value>,
) -> BridgeResult<StrategySettings> {
    let strategy =
        designopt_core::choice!(strategy, ["scheduled_top_down", "uncertainty", "distance"])
            .unwrap_or(strategy);
    let mut options = StrategySettings {
        candidate_count: if strategy == "scheduled_top_down" {
            None
        } else {
            Some(1000)
        },
        retain_candidates: false,
        region: None,
        individual_limit_cadence: IndividualLimitCadence::Every(3),
        exploration_cadence: None,
        exploration_factor: 0.5,
        model_type: None,
    };
    if !matches!(strategy, "uncertainty" | "distance" | "scheduled_top_down") {
        return Err(BridgeError::invalid(
            "strategy must be uncertainty, distance, or scheduled_top_down",
        ));
    }
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            if (name == "region" && strategy == "scheduled_top_down")
                || (matches!(
                    name.as_str(),
                    "individual_limit_cadence"
                        | "exploration_cadence"
                        | "exploration_factor"
                        | "model_type"
                ) && strategy != "scheduled_top_down")
            {
                return Err(BridgeError::invalid(format!(
                    "workflow strategy option {name} does not apply to {strategy}"
                )));
            }
            match name.as_str() {
                "candidate_count" => options.candidate_count = checked_extract(value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(value)?,
                "region" => {
                    options.region = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(predicted_region(value)?)
                    }
                }
                "individual_limit_cadence" => {
                    options.individual_limit_cadence = if let Ok(name) =
                        checked_extract::<String>(value)
                    {
                        match designopt_core::choice!(name.as_str(), ["disabled", "combined-only"])
                        {
                            Some("disabled") => IndividualLimitCadence::Disabled,
                            Some("combined-only") => IndividualLimitCadence::CombinedOnly,
                            _ => {
                                return Err(BridgeError::invalid(
                                    "individual_limit_cadence must be disabled, combined_only, or a positive integer",
                                ));
                            }
                        }
                    } else {
                        IndividualLimitCadence::Every(checked_extract(value)?)
                    }
                }
                "exploration_cadence" => options.exploration_cadence = checked_extract(value)?,
                "exploration_factor" => options.exploration_factor = checked_extract(value)?,
                "model_type" => {
                    options.model_type = Some(
                        TopDownModelType::from_name(&checked_extract::<String>(value)?)
                            .ok_or_else(|| {
                                BridgeError::invalid(
                                    "model_type must be 'gaussian' or 'point-prediction'",
                                )
                            })?,
                    )
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown workflow strategy option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}
