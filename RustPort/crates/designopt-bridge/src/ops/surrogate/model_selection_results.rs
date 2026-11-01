//! Exact typed result records from the owning native/PyO3 conversion contract.
use super::*;

/// Copy native metrics_result evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn metrics_result(
    metrics: &RegressionMetrics,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("mae", metrics.mae.to_owned().to_value())?;
    result.set_item("mse", metrics.mse.to_owned().to_value())?;
    result.set_item("rmse", metrics.rmse.to_owned().to_value())?;
    result.set_item("mape", metrics.mape.to_owned().to_value())?;
    result.set_item("smape", metrics.smape.to_owned().to_value())?;
    result.set_item(
        "median_absolute_error",
        metrics.median_absolute_error.to_owned().to_value(),
    )?;
    result.set_item(
        "mean_bias_error",
        metrics.mean_bias_error.to_owned().to_value(),
    )?;
    result.set_item(
        "mean_absolute_deviation",
        metrics.mean_absolute_deviation.to_owned().to_value(),
    )?;
    result.set_item("maximum_error", metrics.maximum_error.to_owned().to_value())?;
    result.set_item("msle", metrics.msle.to_owned().to_value())?;
    result.set_item("rmsle", metrics.rmsle.to_owned().to_value())?;
    result.set_item("r_squared", metrics.r_squared.to_owned().to_value())?;
    result.set_item(
        "adjusted_r_squared",
        metrics.adjusted_r_squared.to_owned().to_value(),
    )?;
    result.set_item(
        "explained_variance",
        metrics.explained_variance.to_owned().to_value(),
    )?;
    result.set_item(
        "standard_deviation_residuals",
        metrics.standard_deviation_residuals.to_owned().to_value(),
    )?;
    result.set_item("invalid_log_outputs", &metrics.invalid_log_outputs)?;
    Ok(result)
}
