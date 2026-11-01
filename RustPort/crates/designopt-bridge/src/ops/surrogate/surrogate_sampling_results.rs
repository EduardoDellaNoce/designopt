//! Exact typed result records from the owning native/PyO3 conversion contract.
use super::acquisition::selection_result;
use super::*;

/// Copy native distance_result evidence without changing unavailable fields or numerical status.
pub(super) fn distance_result(metric: &DistanceMetric) -> BridgeResult<Record> {
    let mut result = Record::new();
    let name = match metric {
        DistanceMetric::Euclidean => "euclidean",
        DistanceMetric::SquaredEuclidean => "squared-euclidean",
        DistanceMetric::Manhattan => "manhattan",
        DistanceMetric::Chebyshev => "chebyshev",
        DistanceMetric::Cosine => "cosine",
        DistanceMetric::Correlation => "correlation",
        DistanceMetric::Minkowski { power } => {
            result.set_item("power", power)?;
            "minkowski"
        }
        DistanceMetric::StandardizedEuclidean { variance } => {
            result.set_item("variance", variance.to_owned().to_value())?;
            "standardized-euclidean"
        }
        DistanceMetric::Mahalanobis { inverse_covariance } => {
            result.set_item(
                "inverse_covariance",
                inverse_covariance.to_owned().to_value(),
            )?;
            "mahalanobis"
        }
    };
    result.set_item("metric", name)?;
    Ok(result)
}

/// Copy native ray_result evidence without changing unavailable fields or numerical status.
pub(super) fn ray_result(record: &SamplingRayResult) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "initial_membership",
        record.initial_membership.to_owned().to_value(),
    )?;
    result.set_item(
        "same_state_steps",
        record.same_state_steps.to_owned().to_value(),
    )?;
    result.set_item("changed_state_steps", &record.changed_state_steps)?;
    result.set_item(
        "box_boundary_steps",
        record.box_boundary_steps.to_owned().to_value(),
    )?;
    result.set_item("termination", evidence(&record.termination)?)?;
    let history = record
        .history
        .as_ref()
        .map(|records| {
            let mut history = List::new();
            for record in records {
                let mut item = Record::new();
                item.set_item("phase", evidence(&record.phase)?)?;
                item.set_item("ray_indices", &record.ray_indices)?;
                item.set_item("steps", record.steps.to_owned().to_value())?;
                item.set_item("designs", record.designs.to_owned().to_value())?;
                item.set_item("membership", record.membership.to_owned().to_value())?;
                history.append(item)?;
            }
            BridgeResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Copy native two_rays_result evidence without changing unavailable fields or numerical status.
pub(super) fn two_rays_result(record: &TwoRaySamplingEvidence) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("starts", record.starts.to_owned().to_value())?;
    result.set_item("directions", record.directions.to_owned().to_value())?;
    result.set_item("positive", ray_result(&record.positive)?)?;
    result.set_item("negative", ray_result(&record.negative)?)?;
    result.set_item(
        "chord_fractions",
        record
            .chord_fractions
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    Ok(result)
}

/// Copy native line_diagnostics evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn line_diagnostics(
    record: &LineSearchSamplingDiagnostics,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("proposed_candidates", record.proposed_candidates)?;
    result.set_item("novel_candidates", record.novel_candidates)?;
    result.set_item("eligible_candidates", record.eligible_candidates)?;
    result.set_item("selected_rows", record.selected_rows)?;
    result.set_item("used_all_training_starts", record.used_all_training_starts)?;
    result.set_item("boundary_cutoff", record.boundary_cutoff)?;
    result.set_item(
        "used_closest_boundary_fallback",
        record.used_closest_boundary_fallback,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item(
        "predicted_measures",
        record
            .predicted_measures
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item(
        "candidate_margins",
        record
            .candidate_margins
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
    result.set_item(
        "rays",
        record.rays.as_ref().map(two_rays_result).transpose()?,
    )?;
    Ok(result)
}

/// Copy native line_result evidence without changing unavailable fields or numerical status.
pub(super) fn line_result(record: LineSearchSamplingResult) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("selection", selection_result(&record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record.is_in_requested_region.map(|value| value.to_value()),
    )?;
    result.set_item("diagnostics", line_diagnostics(&record.diagnostics)?)?;
    Ok(result)
}

/// Copy native pool_diagnostics evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn pool_diagnostics(
    record: &RegionalSamplingDiagnostics,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    let mut target = Record::new();
    target.set_item("output", record.target.output)?;
    target.set_item("lower", record.target.lower)?;
    target.set_item("upper", record.target.upper)?;
    result.set_item("target", target)?;
    result.set_item("mode", evidence(&record.mode)?)?;
    let mut options = Record::new();
    options.set_item(
        "region_growth_rate",
        record.effective_options.region_growth_rate,
    )?;
    options.set_item(
        "minimum_tolerance_cutoff",
        record.effective_options.minimum_tolerance_cutoff,
    )?;
    options.set_item(
        "maximum_tolerance_cutoff",
        record.effective_options.maximum_tolerance_cutoff,
    )?;
    options.set_item(
        "retain_candidates",
        record.effective_options.retain_candidates,
    )?;
    options.set_item(
        "distance_metric",
        distance_result(&record.effective_options.distance_metric)?,
    )?;
    result.set_item("effective_options", options)?;
    result.set_item(
        "sampling_region",
        Value::Object(ObjectCell::new("DesignBox", record.sampling_region.clone())),
    )?;
    result.set_item("proposed_candidates", record.proposed_candidates)?;
    result.set_item("novel_candidates", record.novel_candidates)?;
    result.set_item("eligible_candidates", record.eligible_candidates)?;
    result.set_item("selected_rows", record.selected_rows)?;
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("used_all_training_region", record.used_all_training_region)?;
    result.set_item("boundary_cutoff", record.boundary_cutoff)?;
    result.set_item(
        "used_closest_boundary_fallback",
        record.used_closest_boundary_fallback,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "proposals",
        record
            .proposals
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
        "predicted_measures",
        record
            .predicted_measures
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item(
        "candidate_margins",
        record
            .candidate_margins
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
    Ok(result)
}

/// Copy native pool_result evidence without changing unavailable fields or numerical status.
pub(super) fn pool_result(record: RegionalSamplingResult) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("selection", selection_result(&record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record.is_in_requested_region.map(|value| value.to_value()),
    )?;
    result.set_item("diagnostics", pool_diagnostics(&record.diagnostics)?)?;
    Ok(result)
}
