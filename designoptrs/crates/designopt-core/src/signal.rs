//! First-order signal filters use trapezoidal updates at actual sample times.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, ArrayView1};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result, finite_differences_coefficients};

/// First-order signal operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FilterKind {
    /// Solve `tau * output' + output = signal` to smooth rapid variation.
    LowPass,
    /// Solve `tau * output' + output = signal'` to smooth a derivative estimate.
    Derivative,
}

/// Response when the requested time constant is smaller than a sample interval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FilterTimeConstantPolicy {
    /// Raise the time constant to the largest interval. This follows the Python default.
    #[default]
    Clamp,
    /// Reject the requested time constant as invalid configuration.
    Error,
}

/// Continuation information for the same filter operation on a later sample chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilterState {
    /// Last filtered output or derivative estimate.
    pub value: f64,
    /// Last unfiltered signal value.
    pub signal_value: f64,
    /// Last sample time.
    pub time: f64,
    /// Effective time constant retained across chunks.
    pub time_constant: f64,
    /// Operation that produced this state.
    pub kind: FilterKind,
}

/// Filter configuration and optional startup or continuation values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterOptions {
    /// Requested positive finite time constant. Defaults to 0.01.
    pub time_constant: f64,
    /// Clamp or reject a time constant below the largest interval.
    pub time_constant_policy: FilterTimeConstantPolicy,
    /// Optional initial output. For derivative filtering this is an initial derivative.
    pub initial_value: Option<f64>,
    /// Previous chunk state. This overrides startup values and the requested time constant.
    pub continuation_state: Option<FilterState>,
    /// Positive initial polynomial degree for derivative estimation. Defaults to three.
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

/// Filtered sample values and the state required to continue the operation.
#[derive(Debug, Clone, Serialize)]
pub struct FilterResult {
    /// One finite filtered value per supplied sample time.
    pub values: Array1<f64>,
    /// Final state, including the effective time constant.
    pub state: FilterState,
}

/// Smooth finite signal samples at strictly increasing times with a first-order low-pass filter.
///
/// Vectors must have equal lengths and contain at least two samples.
/// Return one finite output per sample, preserving the initial signal value.
/// The positive finite time constant is clamped to at least the largest interval, following Python.
/// Larger time constants suppress rapid changes and increase lag.
/// Use `filter_first_order` for startup overrides, explicit clamp policy, and chunk continuation.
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

/// Estimate a filtered derivative from finite samples at strictly increasing times.
///
/// Vectors must have equal lengths and contain at least two samples.
/// Estimate the initial derivative from actual initial sample coordinates using the requested positive polynomial degree.
/// Reduce the degree to the available sample count minus one.
/// Return a finite derivative estimate at every time. Clamp the positive finite time constant to the largest interval.
/// An affine signal retains its constant derivative on irregular grids, subject to rounding error.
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

/// Apply a first-order low-pass or derivative filter with optional startup and continuation state.
///
/// Supply equal-length finite signal and time vectors. Times must strictly increase.
/// Fresh filters need at least two samples. Continuation permits one or more strictly advancing new samples.
/// Return finite outputs and final state. A continuation state must match the operation and retain its effective time constant.
/// Reject a continuation interval longer than that constant rather than changing earlier filter behavior.
///
/// Trapezoidal integration gives output weights using `r = (step / tau) / 2`.
/// Clamping `tau >= step` keeps the previous-output weight at least one third and prevents alternating transients.
/// This conservative clamp prevents sign alternation; trapezoidal integration is stable for every positive time constant.
/// Derivative updates use piecewise-linear signal increments. Startup derivatives use polynomial interpolation at actual times.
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

/// Smooth at least nine finite signal samples with Spencer and Savitzky-Golay weights.
///
/// Return one finite value per sample. Preserve the first and last three samples.
/// Nearby edges use five-point quadratic-fit weights. Interior samples use Spencer's fifteen-point weights.
/// Symmetric polynomial moments preserve cubic trends on a uniform grid.
/// Negative averaging weights can overshoot at sharp transitions. No time grid is supplied or inferred.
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

/// Estimate the initial slope using actual normalized sample coordinates and the available polynomial degree.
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
