//! First-order filters and Spencer smoothing of sampled signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, ArrayView1};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result, finite_differences_coefficients};

/// The operation of [`filter_first_order`]. No default exists: a caller states the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FilterKind {
    /// Solve `tau * output' + output = signal` to smooth rapid variation.
    LowPass,
    /// Solve `tau * output' + output = signal'` to smooth a derivative estimate.
    Derivative,
}

/// What [`filter_first_order`] does when the time constant is smaller than the largest sample interval.
///
/// Default: [`Clamp`](Self::Clamp).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FilterTimeConstantPolicy {
    /// Raise the time constant to the largest interval.
    #[default]
    Clamp,
    /// Return an input error.
    Error,
}

/// The state after a filter call, which continues the same operation on the next chunk of samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilterState {
    /// Last filtered value: the output, or the derivative estimate.
    pub value: f64,
    /// Last unfiltered signal value.
    pub signal_value: f64,
    /// Last sample time.
    pub time: f64,
    /// Time constant in effect, after any clamping. A continuation keeps it.
    pub time_constant: f64,
    /// Operation that produced this state.
    pub kind: FilterKind,
}

/// Options of [`filter_first_order`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterOptions {
    /// Requested time constant, positive and finite, in the units of the times. A larger value smooths more and
    /// lags more. Default: `0.01`.
    pub time_constant: f64,
    /// What a time constant below the largest interval does. Default: [`FilterTimeConstantPolicy::Clamp`].
    pub time_constant_policy: FilterTimeConstantPolicy,
    /// Initial output, finite: the initial derivative for [`FilterKind::Derivative`]. Default: `None`, which
    /// uses the first signal value for a low-pass filter and a polynomial estimate for a derivative.
    pub initial_value: Option<f64>,
    /// State of the previous chunk. When given, it replaces `initial_value`, `time_constant`, and
    /// `time_constant_policy`. Default: `None`, a fresh filter.
    pub continuation_state: Option<FilterState>,
    /// Polynomial degree of the initial derivative estimate, at least 1. Fewer samples lower it to the sample count
    /// minus one. Used only for a fresh derivative filter without `initial_value`. Default: `3`.
    pub startup_polynomial_degree: usize,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self {
            time_constant: 0.01,
            time_constant_policy: FilterTimeConstantPolicy::Clamp,
            initial_value: None,
            continuation_state: None,
            startup_polynomial_degree: 3,
        }
    }
}

/// Result of [`filter_first_order`]: the filtered values and the state to continue with.
#[derive(Debug, Clone, Serialize)]
pub struct FilterResult {
    /// One finite filtered value per sample.
    pub values: Array1<f64>,
    /// State after the last sample.
    pub state: FilterState,
}

/// Smooth a signal with a fresh first-order low-pass filter and the default options.
///
/// The output starts at the first signal value. A time constant below the largest interval is clamped. Use
/// [`filter_first_order`] for an initial value, another policy, or continuation.
///
/// # Errors
///
/// The errors of [`filter_first_order`].
pub fn low_pass_filter_first_order(
    signal: ArrayView1<'_, f64>,
    times: ArrayView1<'_, f64>,
    time_constant: f64,
) -> Result<Array1<f64>> {
    Ok(filter_first_order(
        signal,
        times,
        FilterKind::LowPass,
        &FilterOptions {
            time_constant,
            ..Default::default()
        },
    )?
    .values)
}

/// Estimate a filtered derivative with a fresh first-order derivative filter.
///
/// The initial derivative is the derivative of the interpolating polynomial of degree
/// `startup_polynomial_degree` through the first samples. A time constant below the largest interval is clamped.
/// An affine signal keeps its constant derivative, also on an irregular grid, up to rounding.
///
/// # Errors
///
/// The errors of [`filter_first_order`].
pub fn derivative_with_low_pass_filter(
    signal: ArrayView1<'_, f64>,
    times: ArrayView1<'_, f64>,
    time_constant: f64,
    startup_polynomial_degree: usize,
) -> Result<Array1<f64>> {
    Ok(filter_first_order(
        signal,
        times,
        FilterKind::Derivative,
        &FilterOptions {
            time_constant,
            startup_polynomial_degree,
            ..Default::default()
        },
    )?
    .values)
}

/// Apply a first-order low-pass or derivative filter at the actual sample times.
///
/// The low-pass filter solves `tau * y' + y = u` for the signal `u`; the derivative filter solves
/// `tau * y' + y = u'`. Each step from one sample time to the next integrates the equation with the trapezoidal
/// rule, so irregular sample times are valid. With `r = (step / tau) / 2`, the previous output has the weight
/// `(1 - r) / (1 + r)`. The trapezoidal rule is stable for every positive `tau`, but for `tau < step / 2` that
/// weight is negative, and a transient can alternate in sign. Clamping `tau` to at least the largest step keeps the
/// weight at least one third. The derivative filter treats the signal as piecewise linear between the samples.
///
/// A filter can run over a long signal in chunks: pass the [`FilterState`] of one call as
/// `options.continuation_state` of the next. The time constant then stays the one of the first chunk.
///
/// Inputs: `signal` and `times`, finite, of equal length, with strictly increasing times. A fresh filter needs at
/// least two samples; a continuation needs at least one, after the saved time.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for invalid samples, times, or options; a continuation state of another
///   operation, with nonfinite values, or not before the new times; a continuation interval longer than the
///   saved time constant (clamping it would change the earlier output); or, with
///   [`FilterTimeConstantPolicy::Error`], a time constant below the largest interval.
/// - [`DesignOptError::Numerical`] when an output or the initial derivative is not finite.
pub fn filter_first_order(
    signal: ArrayView1<'_, f64>,
    times: ArrayView1<'_, f64>,
    kind: FilterKind,
    options: &FilterOptions,
) -> Result<FilterResult> {
    if signal.is_empty()
        || signal.len() != times.len()
        || signal
            .iter()
            .chain(times.iter())
            .any(|value| !value.is_finite())
        || times
            .iter()
            .zip(times.iter().skip(1))
            .any(|(first, second)| first >= second)
        || (!options.time_constant.is_finite() || options.time_constant <= 0.0)
        || options
            .initial_value
            .is_some_and(|value| !value.is_finite())
        || (kind == FilterKind::Derivative && options.startup_polynomial_degree == 0)
    {
        return Err(DesignOptError::InvalidInput("filter requires finite equal-length samples, advancing times, and positive finite time constants and startup order".into()));
    }
    let mut largest_step: f64 = 0.0;
    for (&first, &second) in times.iter().zip(times.iter().skip(1)) {
        largest_step = largest_step.max(second - first);
    }
    let mut output = Array1::<f64>::zeros(signal.len());
    let (mut previous_value, mut previous_signal, mut previous_time, tau, start) = if let Some(
        state,
    ) =
        &options.continuation_state
    {
        if state.kind != kind
            || !state.value.is_finite()
            || !state.signal_value.is_finite()
            || !state.time.is_finite()
            || !state.time_constant.is_finite()
            || state.time_constant <= 0.0
            || times[0] <= state.time
        {
            return Err(DesignOptError::InvalidInput("continuation state must be finite, match the filter kind, and precede all new times".into()));
        }
        largest_step = largest_step.max(times[0] - state.time);
        if !largest_step.is_finite() || largest_step > state.time_constant {
            return Err(DesignOptError::InvalidInput(
                "continuation sample interval exceeds the saved effective time constant".into(),
            ));
        }
        (
            state.value,
            state.signal_value,
            state.time,
            state.time_constant,
            0,
        )
    } else {
        if signal.len() < 2 || !largest_step.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "a fresh filter requires at least two samples with finite time intervals".into(),
            ));
        }
        if options.time_constant_policy == FilterTimeConstantPolicy::Error
            && options.time_constant < largest_step
        {
            return Err(DesignOptError::InvalidInput(
                "requested time constant is smaller than a sample interval".into(),
            ));
        }
        let tau = options.time_constant.max(largest_step);
        let initial = if let Some(value) = options.initial_value {
            value
        } else if kind == FilterKind::LowPass {
            signal[0]
        } else {
            initial_derivative(signal, times, options.startup_polynomial_degree)?
        };
        output[0] = initial;
        (initial, signal[0], times[0], tau, 1)
    };
    for index in start..signal.len() {
        let step = times[index] - previous_time;
        let ratio = (step / tau) * 0.5;
        let denominator = 1.0 + ratio;
        let previous_weight = (1.0 - ratio) / denominator;
        let value = if kind == FilterKind::LowPass {
            let signal_weight = ratio / denominator;
            let scale = previous_value
                .abs()
                .max(signal[index].abs())
                .max(previous_signal.abs());
            if scale == 0.0 {
                0.0
            } else {
                let normalized = previous_weight * (previous_value / scale)
                    + signal_weight * (signal[index] / scale)
                    + signal_weight * (previous_signal / scale);
                // These nonnegative weights sum to one, so the exact result cannot exceed the largest magnitude.
                normalized.clamp(-1.0, 1.0) * scale
            }
        } else {
            let difference = signal[index] - previous_signal;
            let normalized_difference = if difference.is_finite() {
                difference / tau
            } else {
                signal[index] / tau - previous_signal / tau
            };
            previous_weight * previous_value + normalized_difference / denominator
        };
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "filtered output is not representable as a finite value".into(),
            ));
        }
        output[index] = value;
        previous_value = value;
        previous_signal = signal[index];
        previous_time = times[index];
    }
    Ok(FilterResult {
        values: output,
        state: FilterState {
            value: previous_value,
            signal_value: previous_signal,
            time: previous_time,
            time_constant: tau,
            kind,
        },
    })
}

/// Smooth a uniformly sampled signal with Spencer's 15-point moving average.
///
/// Interior samples use Spencer's fifteen-point weights. Samples near the ends use the five-point
/// Savitzky-Golay (quadratic-fit) weights. The first and last three samples stay unchanged. The symmetric weights
/// preserve cubic trends on a uniform grid; the function assumes such a grid and takes no times. Negative weights
/// can overshoot at sharp transitions.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for fewer than nine samples or a nonfinite value.
/// - [`DesignOptError::Numerical`] when an output is not finite.
pub fn spencer_smoothing(signal: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    if signal.len() < 9 || signal.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "Spencer smoothing requires at least nine finite samples".into(),
        ));
    }
    let mut output = signal.to_owned();
    for index in 3..signal.len() - 3 {
        let (weights, divisor): (&[f64], f64) = if index < 7 || index >= signal.len() - 7 {
            (&[-3.0, 12.0, 17.0, 12.0, -3.0], 35.0)
        } else {
            (
                &[
                    -3.0, -6.0, -5.0, 3.0, 21.0, 46.0, 67.0, 74.0, 67.0, 46.0, 21.0, 3.0, -5.0,
                    -6.0, -3.0,
                ],
                320.0,
            )
        };
        let start = index - weights.len() / 2;
        let scale = (0..weights.len())
            .map(|offset| signal[start + offset].abs())
            .fold(0.0, f64::max);
        let value = if scale == 0.0 {
            0.0
        } else {
            weights
                .iter()
                .enumerate()
                .map(|(offset, weight)| (weight / divisor) * (signal[start + offset] / scale))
                .sum::<f64>()
                * scale
        };
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "Spencer smoothed output is not representable as a finite value".into(),
            ));
        }
        output[index] = value;
    }
    Ok(output)
}

/// Estimate the initial slope from the interpolating polynomial through the first `degree + 1` samples.
fn initial_derivative(
    signal: ArrayView1<'_, f64>,
    times: ArrayView1<'_, f64>,
    degree: usize,
) -> Result<f64> {
    let order = degree.min(signal.len() - 1);
    let scale = times[order] - times[0];
    if !scale.is_finite() || scale <= 0.0 {
        return Err(DesignOptError::Numerical(
            "initial derivative time span is not positive and finite".into(),
        ));
    }
    let coordinates = Array1::from_iter((0..=order).map(|index| (times[index] - times[0]) / scale));
    let weights = finite_differences_coefficients(coordinates.view(), 1)?;
    let value = weights
        .iter()
        .enumerate()
        .map(|(index, weight)| weight * (signal[index] - signal[0]))
        .sum::<f64>()
        / scale;
    if !value.is_finite() {
        return Err(DesignOptError::Numerical(
            "initial filtered derivative is not representable as a finite value".into(),
        ));
    }
    Ok(value)
}
