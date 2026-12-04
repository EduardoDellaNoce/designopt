//! Finite-difference derivatives of uniformly sampled signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

use ndarray::{Array1, ArrayView1};
use serde::{Deserialize, Serialize};

use crate::stencil_differentiation::weighted_derivative;
use crate::{
    DesignOptError, FiniteDifferenceCoefficientResult, Result,
    finite_differences_coefficients_with_diagnostics,
};

/// The sample spacing of a signal: one step, or all sample coordinates.
///
/// Default: `Step(1.0)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SignalSpacing {
    /// Positive finite spacing shared by adjacent samples.
    Step(f64),
    /// Finite, strictly increasing, uniformly spaced coordinates, one per signal sample.
    Coordinates(Array1<f64>),
}

impl Default for SignalSpacing {
    fn default() -> Self {
        Self::Step(1.0)
    }
}

/// Derivative of a signal with the worst conditioning estimate of the stencils used.
#[derive(Debug, Clone, Serialize)]
pub struct SignalDerivativeResult {
    /// One derivative estimate per original signal sample.
    pub values: Array1<f64>,
    /// Smallest [`reciprocal_condition`](crate::FiniteDifferenceCoefficientResult::reciprocal_condition) of the
    /// stencils used, in `[0, 1]`.
    pub minimum_reciprocal_condition: f64,
    /// True when the reciprocal condition of any stencil used is below `1e-12`.
    pub ill_conditioned: bool,
}

/// Differentiate a finite signal on a uniform grid with polynomial finite-difference stencils.
///
/// Each stencil is centered on its sample and shifted inward at the ends, so every stencil has the full width.
/// The weights are exact for polynomials up to degree `stencil_width - 1`. The response of the target sample is
/// subtracted before weighting, which removes a constant offset even when the computed weights do not sum to
/// exactly zero. The function divides by the step once per derivative order, so no step power can overflow or
/// underflow by itself. The method assumes a smooth signal and a fine enough grid.
///
/// Inputs: `values`, finite; `order` at least 1; `stencil_width` odd, at least 3, larger than `order`, and at
/// most the signal length. A coordinate vector in `spacing` is uniform when every interval differs from the first
/// one by at most the smaller of `1e-6` times the first interval and ten units in the last place of the largest
/// coordinate magnitude (at least 1). The second bound keeps a large coordinate origin from admitting an
/// irregular grid.
///
/// Output: one derivative per sample, and the conditioning of the stencils used. The function prints no warning.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for an invalid order, stencil width, value, or spacing.
/// - [`DesignOptError::Numerical`] when a derivative is not finite. The message names the sample.
pub fn signal_derivative(
    values: ArrayView1<'_, f64>,
    spacing: &SignalSpacing,
    order: usize,
    stencil_width: usize,
) -> Result<SignalDerivativeResult> {
    if order == 0
        || stencil_width < 3
        || stencil_width.is_multiple_of(2)
        || stencil_width > values.len()
        || order >= stencil_width
        || values.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput("signal differentiation requires finite values, positive order, and a valid odd stencil width".into()));
    }
    let step = uniform_spacing(spacing, values.len())?;
    let steps = vec![step; order];
    let mut derivative = Array1::zeros(values.len());
    let mut cache = HashMap::<isize, FiniteDifferenceCoefficientResult>::new();
    let mut minimum_reciprocal_condition: f64 = 1.0;
    let mut ill_conditioned = false;
    for target in 0..values.len() {
        let start = target
            .saturating_sub(stencil_width / 2)
            .min(values.len() - stencil_width);
        let shift = start as isize - target as isize;
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(shift) {
            let offsets =
                Array1::from_iter((0..stencil_width).map(|index| shift as f64 + index as f64));
            entry.insert(finite_differences_coefficients_with_diagnostics(
                offsets.view(),
                order,
                1e-12,
            )?);
        }
        let coefficients = cache
            .get(&shift)
            .expect("signal stencil coefficients are cached");
        minimum_reciprocal_condition =
            minimum_reciprocal_condition.min(coefficients.reciprocal_condition);
        ill_conditioned |= coefficients.ill_conditioned;
        derivative[target] = weighted_derivative(
            coefficients.coefficients.view(),
            (start..start + stencil_width).map(|index| values[index]),
            &steps,
            values[target],
        )
        .map_err(|_| {
            DesignOptError::Numerical(format!(
                "signal derivative at sample {target} is not finite; it leaves the numerical range"
            ))
        })?;
    }
    Ok(SignalDerivativeResult {
        values: derivative,
        minimum_reciprocal_condition,
        ill_conditioned,
    })
}

/// Return the step of `spacing` after the checks of [`signal_derivative`].
fn uniform_spacing(spacing: &SignalSpacing, count: usize) -> Result<f64> {
    let step = match spacing {
        SignalSpacing::Step(step) => *step,
        SignalSpacing::Coordinates(coordinates) => {
            if coordinates.len() != count || coordinates.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::InvalidInput(
                    "signal coordinates must contain one finite value per sample".into(),
                ));
            }
            let first = coordinates[1] - coordinates[0];
            let largest = coordinates
                .iter()
                .map(|value| value.abs())
                .fold(1.0, f64::max);
            let coordinate_tolerance = 10.0 * (largest.next_up() - largest);
            let tolerance = coordinate_tolerance.min(1e-6 * first.abs());
            for index in 1..coordinates.len() {
                let difference = coordinates[index] - coordinates[index - 1];
                if !difference.is_finite()
                    || difference <= 0.0
                    || (difference - first).abs() > tolerance
                {
                    return Err(DesignOptError::InvalidInput(
                        "signal coordinates must strictly increase with uniform intervals".into(),
                    ));
                }
            }
            first
        }
    };
    if !step.is_finite() || step <= 0.0 {
        return Err(DesignOptError::InvalidInput(
            "signal spacing must be positive and finite".into(),
        ));
    }
    Ok(step)
}
