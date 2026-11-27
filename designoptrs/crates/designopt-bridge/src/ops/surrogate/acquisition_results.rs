//! Exact typed result records from the owning native/PyO3 conversion contract.
use super::surrogate_optimal_sampling::trial_result;
use super::*;

/// Copy native optimization_result evidence without changing unavailable fields or numerical status.
///
/// `trials` holds one per-start record per start row, in start order, in the record form of the workflow
/// route (`trial_result`): `design`, `objective` (the negative final score), `converged` (None for an
/// unrefined start), `termination` (snake-case token), `reported_query_rows`, `iterations`, an empty
/// `status_codes`, and `history` None. The record rows sum to `predictor_rows` and the record iterations sum
/// to `optimizer_iterations`. `terminations` keeps the kebab-case names of the same terminations.
pub(in crate::ops::surrogate) fn optimization_result(
    record: &AcquisitionOptimizationResult,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("designs", record.designs.to_value())?;
    result.set_item("acquisition", record.acquisition.to_value())?;
    result.set_item("converged", record.converged)?;
    result.set_item(
        "terminations",
        record
            .terminations
            .iter()
            .map(|value| match value {
                AcquisitionTermination::StepTolerance => "step-tolerance",
                AcquisitionTermination::IterationLimit => "iteration-limit",
                AcquisitionTermination::FixedDomain => "fixed-domain",
                AcquisitionTermination::NotRefined => "not-refined",
            })
            .collect::<Vec<_>>(),
    )?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("optimizer_iterations", record.optimizer_iterations)?;
    result.set_item("objective_history", &record.objective_history)?;
    let mut trials = List::new();
    for trial in &record.trials {
        trials.append(trial_result(trial)?)?;
    }
    result.set_item("trials", trials)?;
    Ok(result)
}

/// Copy native selection_result evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn selection_result(
    record: &CandidateSelection,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("designs", record.designs.to_value())?;
    result.set_item(
        "acquisition",
        record.acquisition.as_ref().map(|value| value.to_value()),
    )?;
    result.set_item(
        "candidates",
        record.candidates.as_ref().map(|value| value.to_value()),
    )?;
    result.set_item(
        "candidate_acquisition",
        record
            .candidate_acquisition
            .as_ref()
            .map(|value| value.to_value()),
    )?;
    result.set_item(
        "optimizer_result",
        record
            .optimizer_result
            .as_ref()
            .map(optimization_result)
            .transpose()?,
    )?;
    result.set_item("used_region_fallback", record.used_region_fallback)?;
    Ok(result)
}
