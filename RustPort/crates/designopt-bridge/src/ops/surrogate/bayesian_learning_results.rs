//! Exact typed result records from the owning native/PyO3 conversion contract.
use super::surrogate_optimal_sampling::{optimizer_controls, trial_result};
use super::*;

/// Copy native bayesian_options_result evidence without changing unavailable fields or numerical status.
pub(super) fn bayesian_options_result(options: &BayesianWorkflowOptions) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("starts_per_output", options.starts_per_output)?;
    result.set_item("optimizer", optimizer_controls(&options.optimizer)?)?;
    result.set_item(
        "nonconvergence",
        match options.nonconvergence {
            SamplingNonconvergence::UseCandidate => "use_candidate",
            SamplingNonconvergence::Error => "error",
        },
    )?;
    result.set_item("retain_diagnostics", options.retain_diagnostics)?;
    Ok(result)
}

/// Copy native batch_result evidence without changing unavailable fields or numerical status.
pub(super) fn batch_result(record: &BayesianOptimizationBatch) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("designs", record.designs.to_owned().to_value())?;
    result.set_item(
        "objective",
        record
            .objective
            .as_ref()
            .map(|values| values.to_owned().to_value()),
    )?;
    result.set_item("converged", record.converged)?;
    result.set_item("reported_query_rows", record.reported_query_rows)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("status_codes", &record.status_codes)?;
    result.set_item(
        "trials",
        record
            .trials
            .as_ref()
            .map(|records| {
                let mut result = List::new();
                for record in records {
                    result.append(trial_result(record)?)?;
                }
                BridgeResult::Ok(result)
            })
            .transpose()?,
    )?;
    Ok(result)
}

/// Copy native bayesian_state_result evidence without changing unavailable fields or numerical status.
pub(super) fn bayesian_state_result(records: &Vec<BayesianOutputSelection>) -> BridgeResult<Value> {
    let mut result = List::new();
    for record in records {
        let mut item = Record::new();
        item.set_item("output", record.output)?;
        item.set_item(
            "effective_options",
            bayesian_options_result(&record.effective_options)?,
        )?;
        item.set_item(
            "starts",
            record
                .starts
                .as_ref()
                .map(|values| values.to_owned().to_value()),
        )?;
        item.set_item(
            "optimization",
            record.optimization.as_ref().map(batch_result).transpose()?,
        )?;
        item.set_item(
            "acquisition",
            record
                .acquisition
                .as_ref()
                .map(|values| values.to_owned().to_value()),
        )?;
        item.set_item(
            "selected_designs",
            record.selected_designs.to_owned().to_value(),
        )?;
        item.set_item("sampler_calls", record.sampler_calls)?;
        item.set_item("optimizer_calls", record.optimizer_calls)?;
        item.set_item("eligible_refinements", record.eligible_refinements)?;
        item.set_item("elapsed_seconds", record.elapsed_seconds)?;
        result.append(item)?;
    }
    Ok(result.to_value())
}
