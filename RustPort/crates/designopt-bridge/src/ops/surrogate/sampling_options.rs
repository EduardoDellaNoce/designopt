//! Exact native sampling options and fixed distance controls.
use super::*;

/// Parse distance_metric with the owning conversion contract and unchanged native defaults.
fn distance_metric(dictionary: &Value) -> BridgeResult<DistanceMetric> {
    let mut name = "euclidean".to_string();
    let mut power = None;
    let mut variance = None;
    let mut inverse_covariance = None;
    for (key, value) in dictionary.as_record()? {
        let key = key.clone();
        match key.as_str() {
            "metric" => name = checked_extract(value)?,
            "power" => power = Some(checked_extract::<f64>(value)?),
            "variance" => variance = Some(vector(value)?),
            "inverse_covariance" => inverse_covariance = Some(matrix(value)?),
            _ => {
                return Err(BridgeError::invalid(format!(
                    "unknown sampling distance option: {key}"
                )));
            }
        }
    }
    if (power.is_some() && name != "minkowski")
        || (variance.is_some() && name != "standardized-euclidean")
        || (inverse_covariance.is_some() && name != "mahalanobis")
    {
        return Err(BridgeError::invalid(
            "distance parameters must belong to the selected metric",
        ));
    }
    Ok(match name.as_str() {
        "euclidean" => DistanceMetric::Euclidean,
        "squared-euclidean" => DistanceMetric::SquaredEuclidean,
        "manhattan" => DistanceMetric::Manhattan,
        "chebyshev" => DistanceMetric::Chebyshev,
        "cosine" => DistanceMetric::Cosine,
        "correlation" => DistanceMetric::Correlation,
        "minkowski" => DistanceMetric::Minkowski {
            power: power.ok_or_else(|| BridgeError::invalid("minkowski requires power"))?,
        },
        "standardized-euclidean" => DistanceMetric::StandardizedEuclidean {
            variance: variance
                .ok_or_else(|| BridgeError::invalid("standardized_euclidean requires variance"))?,
        },
        "mahalanobis" => DistanceMetric::Mahalanobis {
            inverse_covariance: inverse_covariance
                .ok_or_else(|| BridgeError::invalid("mahalanobis requires inverse_covariance"))?,
        },
        _ => {
            return Err(BridgeError::invalid("unsupported sampling distance metric"));
        }
    })
}
/// Parse line_options with the owning conversion contract and unchanged native defaults.
pub(super) fn line_options(dictionary: Option<&Value>) -> BridgeResult<LineSearchSamplingOptions> {
    let mut options = LineSearchSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "vector_norm" => options.vector_norm = checked_extract(value)?,
                "maximum_line_search_iterations" => {
                    options.maximum_line_search_iterations = checked_extract(value)?
                }
                "step_tolerance" => options.step_tolerance = checked_extract(value)?,
                "sample_starts_with_replacement" => {
                    options.sample_starts_with_replacement = checked_extract(value)?
                }
                "direction_bounds" => options.direction_bounds = checked_extract(value)?,
                "minimum_tolerance_cutoff" => {
                    options.minimum_tolerance_cutoff = checked_extract(value)?
                }
                "maximum_tolerance_cutoff" => {
                    options.maximum_tolerance_cutoff = checked_extract(value)?
                }
                "retain_rays" => options.retain_rays = checked_extract(value)?,
                "retain_history" => options.retain_history = checked_extract(value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(value)?,
                "first_search" => {
                    options.first_search = match checked_extract::<String>(value)?.as_str() {
                        "bracketing" => RaySearchStrategy::Bracketing,
                        "linear" => RaySearchStrategy::Linear,
                        "none" => RaySearchStrategy::None,
                        _ => {
                            return Err(BridgeError::invalid(
                                "first_search must be bracketing, linear, or none",
                            ));
                        }
                    }
                }
                "distance_metric" => options.distance_metric = distance_metric(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown line-search sampling option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}
/// Parse pool_options with the owning conversion contract and unchanged native defaults.
pub(super) fn pool_options(dictionary: Option<&Value>) -> BridgeResult<RegionalPoolOptions> {
    let mut options = RegionalPoolOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "region_growth_rate" => options.region_growth_rate = checked_extract(value)?,
                "minimum_tolerance_cutoff" => {
                    options.minimum_tolerance_cutoff = checked_extract(value)?
                }
                "maximum_tolerance_cutoff" => {
                    options.maximum_tolerance_cutoff = checked_extract(value)?
                }
                "retain_candidates" => options.retain_candidates = checked_extract(value)?,
                "distance_metric" => options.distance_metric = distance_metric(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown regional-pool option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}
