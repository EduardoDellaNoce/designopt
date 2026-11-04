//! Finite-difference conditioning describes sensitivity of the stencil's polynomial moment equations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::{DMatrix, linalg::SVD};
use ndarray::{Array1, ArrayView1};
use serde::Serialize;

use crate::{DesignOptError, Result, finite_differences_coefficients};

/// Finite-difference coefficients and a singular-value estimate of moment-system conditioning.
#[derive(Debug, Clone, Serialize)]
pub struct FiniteDifferenceCoefficientResult {
    /// Polynomial derivative weights in the caller's original offset order.
    pub coefficients: Array1<f64>,
    /// Smallest divided by largest singular value of the raw polynomial moment matrix, from zero through one.
    pub reciprocal_condition: f64,
    /// True when the reciprocal condition estimate is below the caller-selected threshold.
    pub ill_conditioned: bool,
}

/// Construct polynomial finite-difference weights and diagnose their raw moment-system conditioning.
///
/// Inputs follow `finite_differences_coefficients`: distinct finite real offsets and an order below the positive node count.
/// `conditioning_threshold` must lie in `[0,1]`; Python's default is `1e-12`.
/// Return coefficients even when the estimate is below that threshold. The Boolean signal supports caller-owned warnings.
/// The native library does not print or change global warning state.
///
/// Entry `(degree,node)` of the moment matrix is `offset[node].powi(degree)`.
/// Singular value decomposition estimates its two-norm reciprocal condition, as in Python's coefficient diagnostic.
/// A small value means that perturbing these equations can strongly change their solved coefficients.
/// It does not prove that a particular derivative is inaccurate. Offset units can strongly affect the raw condition estimate.
/// Nonfinite matrix powers or a bounded nonconvergent decomposition return numerical errors.
pub fn finite_differences_coefficients_with_diagnostics(
    offsets: ArrayView1<'_, f64>,
    order: usize,
    conditioning_threshold: f64,
) -> Result<FiniteDifferenceCoefficientResult> {
    if !conditioning_threshold.is_finite() || !(0.0..=1.0).contains(&conditioning_threshold) {
        return Err(DesignOptError::InvalidInput(
            "finite-difference conditioning threshold must lie in [0,1]".into(),
        ));
    }
    let coefficients = finite_differences_coefficients(offsets, order)?;
    let count = offsets.len();
    if count
        .checked_mul(count)
        .and_then(|size| size.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "finite-difference moment matrix exceeds addressable memory".into(),
        ));
    }
    let matrix = DMatrix::from_fn(count, count, |degree, node| {
        offsets[node].powi(degree as i32)
    });
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "finite-difference moment matrix contains unrepresentable powers".into(),
        ));
    }
    let decomposition = SVD::try_new_unordered(matrix, false, false, f64::EPSILON, 1000)
        .ok_or_else(|| {
            DesignOptError::Numerical(
                "finite-difference moment-system singular-value decomposition did not converge"
                    .into(),
            )
        })?;
    if decomposition
        .singular_values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(DesignOptError::Numerical(
            "finite-difference moment-system singular values are not finite and nonnegative".into(),
        ));
    }
    let largest = decomposition
        .singular_values
        .iter()
        .copied()
        .fold(0.0, f64::max);
    let smallest = decomposition
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let reciprocal_condition = if largest == 0.0 {
        0.0
    } else {
        smallest / largest
    };
    Ok(FiniteDifferenceCoefficientResult {
        coefficients,
        reciprocal_condition,
        ill_conditioned: reciprocal_condition < conditioning_threshold,
    })
}
