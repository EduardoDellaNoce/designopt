//! Exact typed result records from the owning native/PyO3 conversion contract.
use super::acquisition::selection_result;
use super::*;

/// Copy native optimizer_controls evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn optimizer_controls(
    options: &AcquisitionOptimizerOptions,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("maximum_iterations", options.maximum_iterations)?;
    result.set_item("initial_step", options.initial_step)?;
    result.set_item("step_tolerance", options.step_tolerance)?;
    result.set_item("retain_history", options.retain_history)?;
    Ok(result)
}

/// Copy native trial_result evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn trial_result(
    record: &SamplingOptimizationTrial,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("design", record.design.to_owned().to_value())?;
    result.set_item("objective", record.objective)?;
    result.set_item("converged", record.converged)?;
    result.set_item("termination", &record.termination)?;
    result.set_item("reported_query_rows", record.reported_query_rows)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("status_codes", &record.status_codes)?;
    let history = record
        .history
        .as_ref()
        .map(|records| {
            let mut history = List::new();
            for record in records {
                let mut item = Record::new();
                item.set_item("iteration", record.iteration)?;
                item.set_item("design", record.design.to_owned().to_value())?;
                item.set_item("acquisition", record.acquisition)?;
                item.set_item("constraint_residual", record.constraint_residual)?;
                item.set_item("relative_step", record.relative_step)?;
                history.append(item)?;
            }
            BridgeResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Copy native diagnostics_result evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn diagnostics_result(
    record: &OptimalSamplingDiagnostics,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    let mut target = Record::new();
    target.set_item("output", record.target.output)?;
    target.set_item("lower", record.target.lower)?;
    target.set_item("upper", record.target.upper)?;
    result.set_item("target", target)?;
    result.set_item("mode", evidence(&record.mode)?)?;
    let mut options = Record::new();
    options.set_item("trial_count", record.effective_options.trial_count)?;
    options.set_item(
        "exploration_factor",
        record.effective_options.exploration_factor,
    )?;
    options.set_item(
        "optimizer",
        optimizer_controls(&record.effective_options.optimizer)?,
    )?;
    options.set_item(
        "nonconvergence",
        match record.effective_options.nonconvergence {
            SamplingNonconvergence::UseCandidate => "use_candidate",
            SamplingNonconvergence::Error => "error",
        },
    )?;
    options.set_item(
        "retain_candidates",
        record.effective_options.retain_candidates,
    )?;
    result.set_item("effective_options", options)?;
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("acquisition_calls", record.acquisition_calls)?;
    result.set_item("constraint_calls", record.constraint_calls)?;
    result.set_item("optimizer_calls", record.optimizer_calls)?;
    result.set_item("combined_converged", record.combined_converged)?;
    result.set_item("reported_optimizer_rows", record.reported_optimizer_rows)?;
    result.set_item(
        "reported_optimizer_iterations",
        record.reported_optimizer_iterations,
    )?;
    result.set_item("novel_candidates", record.novel_candidates)?;
    result.set_item("regional_candidates", record.regional_candidates)?;
    result.set_item("selected_rows", record.selected_rows)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "used_start_fallback",
        record.used_start_fallback.to_owned().to_value(),
    )?;
    result.set_item(
        "starts",
        record
            .starts
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item(
        "candidate_acquisition",
        record
            .candidate_acquisition
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item(
        "candidate_membership",
        record
            .candidate_membership
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    let mut trials = List::new();
    for trial in &record.trial_results {
        trials.append(trial_result(trial)?)?;
    }
    result.set_item("trial_results", trials)?;
    Ok(result)
}

/// Copy native sampling_result evidence without changing unavailable fields or numerical status.
pub(super) fn sampling_result(record: OptimalSamplingResult) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("selection", selection_result(&record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record.is_in_requested_region.map(|value| value.to_value()),
    )?;
    result.set_item("diagnostics", diagnostics_result(&record.diagnostics)?)?;
    Ok(result)
}
