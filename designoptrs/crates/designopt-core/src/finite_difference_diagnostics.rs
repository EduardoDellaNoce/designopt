//! Conditioning diagnostic of finite-difference coefficients.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::{DMatrix, linalg::SVD};
use ndarray::{Array1, ArrayView1};
use serde::Serialize;

use crate::{DesignOptError, Result, finite_differences_coefficients};

/// Finite-difference coefficients with a conditioning estimate of their moment system.
#[derive(Debug, Clone, Serialize)]
pub struct FiniteDifferenceCoefficientResult {
    /// Derivative weights, in the order of the input offsets.
    pub coefficients: Array1<f64>,
    /// Smallest divided by largest singular value of the moment matrix, in `[0, 1]`. Zero means singular.
    pub reciprocal_condition: f64,
    /// True when `reciprocal_condition` is below the `conditioning_threshold` of the call.
    pub ill_conditioned: bool,
}

/// Compute finite-difference weights and estimate the conditioning of their moment system.
///
/// The weights solve the polynomial moment equations: entry `(degree, node)` of the moment matrix is
/// `offset[node].powi(degree)`. A singular value decomposition gives the reciprocal two-norm condition number
/// of that matrix. A small value means that a small change of the equations can strongly change the weights.
/// It does not prove that a particular derivative is inaccurate. The matrix is not scaled, so the offset units
/// change the estimate.
///
/// Inputs: `offsets` and `order` as in [`finite_differences_coefficients`], and `conditioning_threshold` in
/// `[0, 1]`. The function returns the weights also when the estimate is below the threshold. It prints nothing;
/// the caller decides how to warn about [`FiniteDifferenceCoefficientResult::ill_conditioned`].
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for a threshold outside `[0, 1]`, invalid offsets or order, or a moment
///   matrix too large to address.
/// - [`DesignOptError::Numerical`] when a matrix power is not finite or the decomposition does not converge.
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
