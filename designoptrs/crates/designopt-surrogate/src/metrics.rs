//! Weighted regression error metrics: [`regression_metrics`].

use crate::protocol::normalized_observation_weights;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};

/// Weighted regression metrics, one value per response output.
///
/// In the formulas, `y` is the observation, `p` the prediction, `r = y - p` the residual, and `mean` the weighted
/// mean over the rows with a positive weight. NaN marks a metric that is undefined or unavailable for an output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegressionMetrics {
    /// Mean absolute error `mean(|r|)`.
    pub mae: Array1<f64>,
    /// Mean squared error, the square of `rmse`. It can be positive infinity or zero at the limits of the `f64`
    /// range while `rmse` is finite and positive.
    pub mse: Array1<f64>,
    /// Root mean squared error `sqrt(mean(r^2))`.
    pub rmse: Array1<f64>,
    /// Mean absolute percentage error `100 mean(|r| / |y|)`, in percent. Each `|y|` is raised to at least the
    /// floating-point spacing above the largest `|y|` of the output, so a zero `|y|` gives a large finite term.
    pub mape: Array1<f64>,
    /// Symmetric mean absolute percentage error `100 mean(|r| / ((|y| + |p|) / 2))`, in percent. Each denominator
    /// is raised to at least the spacing above the largest `|y|` or `|p|` of the output.
    pub smape: Array1<f64>,
    /// Weighted median of `|r|`.
    pub median_absolute_error: Array1<f64>,
    /// Mean bias `mean(r)`. A positive value means that the predictions are too low.
    pub mean_bias_error: Array1<f64>,
    /// Mean absolute deviation of the residuals from their mean, `mean(|r - mean(r)|)`.
    pub mean_absolute_deviation: Array1<f64>,
    /// Largest `|r|` over all rows, including the rows with zero weight.
    pub maximum_error: Array1<f64>,
    /// Mean squared logarithmic error `mean((ln(1 + y) - ln(1 + p))^2)`; NaN for an output in
    /// `invalid_log_outputs`.
    pub msle: Array1<f64>,
    /// Square root of `msle`; NaN for an output in `invalid_log_outputs`.
    pub rmsle: Array1<f64>,
    /// Coefficient of determination `1 - mean(r^2) / mean((y - mean(y))^2)`. It can be negative infinity.
    /// NaN for a constant observed output.
    pub r_squared: Array1<f64>,
    /// `1 - (1 - R^2) (n - 1) / (n - k - 1)` for `n` rows with positive weight and `k` predictors. NaN without a
    /// predictor count, for `n - 1 <= k`, or for a constant observed output.
    pub adjusted_r_squared: Array1<f64>,
    /// Explained variance `1 - var(r) / var(y)`. NaN for a constant observed output.
    pub explained_variance: Array1<f64>,
    /// Standard deviation of the residuals `sqrt(mean((r - mean(r))^2))`.
    pub standard_deviation_residuals: Array1<f64>,
    /// Outputs with a negative observation or prediction in a row with positive weight. Their logarithmic metrics
    /// are NaN.
    pub invalid_log_outputs: Vec<usize>,
}

/// Compare observed and predicted responses and return [`RegressionMetrics`].
///
/// `truth` and `predicted` have the same nonempty shape, one row per observation and one column per output, with
/// finite values. `weights` holds one finite, nonnegative weight per row with a positive sum; `None` gives equal
/// weights. The weights are divided by their largest value before the sums, so a raw sum may overflow. A row with
/// zero weight affects only the maximum error. `n_predictors` is the predictor count `k` of the adjusted `R^2`.
///
/// Root mean squares scale each column by its largest magnitude before they square it. The scale cancels, and the
/// squares do not overflow or underflow, so small and large finite residuals stay exact to rounding.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for mismatched, empty, or nonfinite matrices, or invalid weights.
/// [`DesignOptError::Numerical`], naming the quantity, when a residual, a centered value, the maximum error, or an
/// SMAPE denominator is not a finite `f64`.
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
    let normalized = normalized_observation_weights(weights, truth.nrows())?;
    let active: Vec<usize> = (0..truth.nrows())
        .filter(|&i| weights.is_none_or(|w| w[i] > 0.0))
        .collect();
    let effective_weights: Vec<f64> = active.iter().map(|&i| normalized[i]).collect();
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
        let residuals: Vec<f64> = active
            .iter()
            .map(|&i| truth[[i, j]] - predicted[[i, j]])
            .collect();
        require_representable(&residuals, "residual y - p")?;
        let maximum = (0..truth.nrows())
            .map(|i| (truth[[i, j]] - predicted[[i, j]]).abs())
            .fold(0.0_f64, f64::max);
        require_representable(&[maximum], "maximum error max(abs(y - p))")?;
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
        let mean_y: f64 = active.iter().map(|&i| normalized[i] * truth[[i, j]]).sum();
        let bias: f64 = effective_weights
            .iter()
            .zip(&residuals)
            .map(|(&w, &r)| w * r)
            .sum();
        let centered_residuals: Vec<f64> = residuals.iter().map(|&r| r - bias).collect();
        let centered_truth: Vec<f64> = active.iter().map(|&i| truth[[i, j]] - mean_y).collect();
        require_representable(&centered_residuals, "centered residual r - b")?;
        require_representable(&centered_truth, "centered observation y - y_mean")?;
        result.mean_bias_error[j] = bias;
        result.rmse[j] = weighted_root_mean_square(&residuals, &effective_weights);
        result.mse[j] = result.rmse[j].powi(2);
        result.standard_deviation_residuals[j] =
            weighted_root_mean_square(&centered_residuals, &effective_weights);
        let truth_root = weighted_root_mean_square(&centered_truth, &effective_weights);
        let mut log_error = 0.0;
        let mut invalid_log = false;
        let mut ordered = Vec::with_capacity(active.len());
        for (local, &i) in active.iter().enumerate() {
            let y = truth[[i, j]];
            let p = predicted[[i, j]];
            let absolute = residuals[local].abs();
            let w = normalized[i];
            result.mae[j] += w * absolute;
            // Multiply weights before division, matching the target percentage-error arithmetic.
            result.mape[j] += w * absolute / y.abs().max(floor_truth);
            let symmetric_denominator = ((y.abs() + p.abs()) / 2.0).max(floor_both);
            require_representable(
                &[symmetric_denominator],
                "SMAPE denominator (abs(y) + abs(p))/2",
            )?;
            result.smape[j] += w * absolute / symmetric_denominator;
            result.mean_absolute_deviation[j] += w * centered_residuals[local].abs();
            if y < 0.0 || p < 0.0 {
                invalid_log = true;
            } else {
                log_error += w * (y.ln_1p() - p.ln_1p()).powi(2);
            }
            ordered.push((absolute, w));
        }
        result.mape[j] *= 100.0;
        result.smape[j] *= 100.0;
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = ordered.iter().map(|entry| entry.1).sum();
        let half = total / 2.0;
        let tolerance = 8.0 * spacing(total);
        let mut cumulative = 0.0;
        for (index, &(value, weight)) in ordered.iter().enumerate() {
            cumulative += weight;
            if cumulative >= half - tolerance {
                result.median_absolute_error[j] =
                    if index + 1 < ordered.len() && (cumulative - half).abs() <= tolerance {
                        value / 2.0 + ordered[index + 1].0 / 2.0
                    } else {
                        value
                    };
                break;
            }
        }
        if invalid_log {
            result.invalid_log_outputs.push(j);
        } else {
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
            result.r_squared[j] = 1.0 - (result.rmse[j] / truth_root).powi(2);
            result.explained_variance[j] =
                1.0 - (result.standard_deviation_residuals[j] / truth_root).powi(2);
            if let Some(k) = n_predictors
                && active.len().saturating_sub(1) > k
            {
                result.adjusted_r_squared[j] = 1.0
                    - (1.0 - result.r_squared[j]) * (active.len() - 1) as f64
                        / (active.len() - k - 1) as f64;
            }
        }
    }
    Ok(result)
}

/// Return a weighted root mean square without squaring values at their original scale.
/// Inputs are finite aligned slices with normalized nonnegative weights. A zero column gives zero.
fn weighted_root_mean_square(values: &[f64], weights: &[f64]) -> f64 {
    let scale = values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    scale
        * values
            .iter()
            .zip(weights)
            .map(|(&v, &w)| w * (v / scale).powi(2))
            .sum::<f64>()
            .sqrt()
}

/// Return the spacing above a finite nonnegative magnitude. Zero uses the smallest positive subnormal.
fn spacing(value: f64) -> f64 {
    value.next_up() - value
}

/// Reject an unrepresentable residual quantity by name. Constant-target NaN ratios have a separate meaning.
fn require_representable(values: &[f64], quantity: &str) -> Result<()> {
    if !values.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(format!(
            "the {quantity} is not representable in double precision; the data lie outside the numeric domain of the metrics"
        )));
    }
    Ok(())
}
