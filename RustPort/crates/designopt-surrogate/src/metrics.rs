//! Weighted regression diagnostics with explicit undefined-result signals.

use crate::protocol::validate_weights;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};

/// One value per response output. Undefined mathematical ratios and unavailable logarithmic metrics use NaN.
/// MAPE can be positive infinity near zero observations. Other arithmetic range failures return an error.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegressionMetrics {
    pub mae: Array1<f64>,
    pub mse: Array1<f64>,
    pub rmse: Array1<f64>,
    pub mape: Array1<f64>,
    pub smape: Array1<f64>,
    pub median_absolute_error: Array1<f64>,
    pub mean_bias_error: Array1<f64>,
    pub mean_absolute_deviation: Array1<f64>,
    pub maximum_error: Array1<f64>,
    pub msle: Array1<f64>,
    pub rmsle: Array1<f64>,
    pub r_squared: Array1<f64>,
    pub adjusted_r_squared: Array1<f64>,
    pub explained_variance: Array1<f64>,
    pub standard_deviation_residuals: Array1<f64>,
    /// Outputs with negative positive-weight observations or predictions. Their logarithmic metrics are unavailable.
    pub invalid_log_outputs: Vec<usize>,
}

/// Compare equally shaped finite nonempty response matrices. Return weighted metrics per output.
/// Weights are finite and nonnegative, with positive finite sum. Zero-weight rows affect maximum error only.
/// Residuals are observed minus predicted. Positive bias means the prediction is too low.
/// R-squared and explained variance are NaN when observed variation is no larger than one floating-point spacing.
/// Adjusted R-squared also requires a predictor count and more than `predictors + 1` positive-weight rows.
/// The direct squared-error formulas support ordinary engineering magnitudes; arithmetic overflow returns a named error.
pub fn regression_metrics(
    truth: ArrayView2<'_, f64>,
    predicted: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    n_predictors: Option<usize>,
) -> Result<RegressionMetrics> {
    if truth.dim() != predicted.dim()
        || truth.nrows() == 0
        || truth.ncols() == 0
        || !truth.iter().chain(predicted.iter()).all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "regression metrics require equal finite nonempty response matrices".into(),
        ));
    }
    let raw_weights = weights.map_or_else(|| Array1::ones(truth.nrows()), |w| w.to_owned());
    validate_weights(raw_weights.view(), truth.nrows())?;
    let active: Vec<usize> = (0..truth.nrows())
        .filter(|&i| raw_weights[i] > 0.0)
        .collect();
    let total = raw_weights.sum();
    let normalized = &raw_weights / total;
    let outputs = truth.ncols();
    let zero = || Array1::zeros(outputs);
    let missing = || Array1::from_elem(outputs, f64::NAN);
    let mut result = RegressionMetrics {
        mae: zero(),
        mse: zero(),
        rmse: zero(),
        mape: zero(),
        smape: zero(),
        median_absolute_error: zero(),
        mean_bias_error: zero(),
        mean_absolute_deviation: zero(),
        maximum_error: zero(),
        msle: missing(),
        rmsle: missing(),
        r_squared: missing(),
        adjusted_r_squared: missing(),
        explained_variance: missing(),
        standard_deviation_residuals: zero(),
        invalid_log_outputs: vec![],
    };
    for j in 0..outputs {
        let maximum = (0..truth.nrows())
            .map(|i| (truth[[i, j]] - predicted[[i, j]]).abs())
            .fold(0.0_f64, f64::max);
        require_finite(maximum, "maximum_error")?;
        result.maximum_error[j] = maximum;
        let largest_truth = active
            .iter()
            .map(|&i| truth[[i, j]].abs())
            .fold(0.0_f64, f64::max);
        let largest_prediction = active
            .iter()
            .map(|&i| predicted[[i, j]].abs())
            .fold(0.0_f64, f64::max);
        let floor_truth = spacing(largest_truth);
        let floor_both = spacing(largest_truth.max(largest_prediction));
        require_finite(floor_truth, "mape denominator floor")?;
        require_finite(floor_both, "smape denominator floor")?;
        let mean_y: f64 = active.iter().map(|&i| normalized[i] * truth[[i, j]]).sum();
        let bias: f64 = active
            .iter()
            .map(|&i| normalized[i] * (truth[[i, j]] - predicted[[i, j]]))
            .sum();
        let mut residual_variance = 0.0;
        let mut truth_variance = 0.0;
        let mut log_error = 0.0;
        let mut invalid_log = false;
        let mut ordered = Vec::with_capacity(active.len());
        for &i in &active {
            let y = truth[[i, j]];
            let p = predicted[[i, j]];
            let r = y - p;
            let w = normalized[i];
            result.mae[j] += w * r.abs();
            result.mse[j] += w * r * r;
            result.mape[j] += 100.0 * w * (r.abs() / y.abs().max(floor_truth));
            let symmetric_denominator = ((y.abs() + p.abs()) / 2.0).max(floor_both);
            require_finite(symmetric_denominator, "smape denominator")?;
            result.smape[j] += 100.0 * w * (r.abs() / symmetric_denominator);
            result.mean_absolute_deviation[j] += w * (r - bias).abs();
            residual_variance += w * (r - bias).powi(2);
            truth_variance += w * (y - mean_y).powi(2);
            if y < 0.0 || p < 0.0 {
                invalid_log = true;
            } else {
                log_error += w * (y.ln_1p() - p.ln_1p()).powi(2);
            }
            ordered.push((r.abs(), w));
        }
        result.mean_bias_error[j] = bias;
        result.rmse[j] = result.mse[j].sqrt();
        result.standard_deviation_residuals[j] = residual_variance.sqrt();
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = 0.0;
        for (index, &(value, weight)) in ordered.iter().enumerate() {
            cumulative += weight;
            if cumulative >= 0.5 - 8.0 * f64::EPSILON {
                result.median_absolute_error[j] = if index + 1 < ordered.len()
                    && (cumulative - 0.5).abs() <= 8.0 * f64::EPSILON
                {
                    value / 2.0 + ordered[index + 1].0 / 2.0
                } else {
                    value
                };
                break;
            }
        }
        for (name, value) in [
            ("mae", result.mae[j]),
            ("mse", result.mse[j]),
            ("smape", result.smape[j]),
            ("mean_bias_error", bias),
            ("mean_absolute_deviation", result.mean_absolute_deviation[j]),
            ("residual_variance", residual_variance),
            ("r_squared denominator", truth_variance),
        ] {
            require_finite(value, name)?;
        }
        if invalid_log {
            result.invalid_log_outputs.push(j);
        } else {
            require_finite(log_error, "msle")?;
            result.msle[j] = log_error;
            result.rmsle[j] = log_error.sqrt();
        }
        let low = active
            .iter()
            .map(|&i| truth[[i, j]])
            .fold(f64::INFINITY, f64::min);
        let high = active
            .iter()
            .map(|&i| truth[[i, j]])
            .fold(f64::NEG_INFINITY, f64::max);
        if high - low > floor_truth {
            result.r_squared[j] = 1.0 - result.mse[j] / truth_variance;
            result.explained_variance[j] = 1.0 - residual_variance / truth_variance;
            require_finite(result.r_squared[j], "r_squared")?;
            require_finite(result.explained_variance[j], "explained_variance")?;
            if let Some(k) = n_predictors
                && active.len().saturating_sub(1) > k
            {
                result.adjusted_r_squared[j] = 1.0
                    - (1.0 - result.r_squared[j]) * (active.len() - 1) as f64
                        / (active.len() - k - 1) as f64;
                require_finite(result.adjusted_r_squared[j], "adjusted_r_squared")?;
            }
        }
        if result.mape[j].is_nan() {
            return Err(DesignOptError::Numerical(
                "mape is undefined from arithmetic range failure".into(),
            ));
        }
    }
    Ok(result)
}

/// Return the spacing above a finite nonnegative magnitude. Zero uses the smallest positive subnormal.
fn spacing(value: f64) -> f64 {
    value.next_up() - value
}

/// Return a named numerical-range error for a nonfinite required metric.
fn require_finite(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(DesignOptError::Numerical(format!(
            "{name} is not finite; inputs exceed the supported numerical range"
        )));
    }
    Ok(())
}
