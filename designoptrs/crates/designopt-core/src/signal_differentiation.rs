//! Uniform signal differentiation validates coordinate spacing independently of a large coordinate origin.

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

/// Either explicit uniform spacing or all physical signal coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SignalSpacing {
    /// Positive finite spacing shared by adjacent samples.
    Step(f64),
    /// Finite strictly increasing equally spaced coordinates, with one value per signal sample.
    Coordinates(Array1<f64>),
}

impl Default for SignalSpacing {
    fn default() -> Self {
        Self::Step(1.0)
    }
}

/// Differentiated signal values with the worst raw stencil-conditioning estimate used across its shifted windows.
#[derive(Debug, Clone, Serialize)]
pub struct SignalDerivativeResult {
    /// One derivative estimate per original signal sample.
    pub values: Array1<f64>,
    /// Smallest reciprocal moment-system condition estimate across all used stencil windows.
    pub minimum_reciprocal_condition: f64,
    /// True when any used stencil has reciprocal condition below Python's `1e-12` warning threshold.
    pub ill_conditioned: bool,
}

/// Differentiate a finite one-dimensional signal on a uniform physical grid, including shifted endpoint stencils.
///
/// The derivative order is positive. Stencil width must be odd, at least three, no larger than the signal, and exceed the order.
/// Spacing can be a positive scalar or an aligned finite increasing coordinate vector.
/// Coordinate interval errors are bounded by both ten coordinate spacings and `1e-6` of the first interval.
/// This prevents a large coordinate origin from admitting a materially irregular grid.
/// The physical step must be positive and finite. Divide by it once per derivative order.
///
/// Center each stencil inside the signal and shift its full width at endpoints.
/// Polynomial weights reproduce derivatives through the stencil degree. Subtract each derivative sample's response before weighting.
/// This removes constant response offsets without assuming that computed weights sum to exactly zero.
/// Sequential division never forms a step power that could underflow or overflow by itself.
/// Return derivative values and conditioning evidence without printing warnings or changing global state.
/// Numerical-domain errors name the spacing or derivative sample. Signal smoothness and sufficient grid resolution remain caller assumptions.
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

/// Validate one scalar spacing or a uniform finite coordinate vector with the source contract's two independent tolerances.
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
