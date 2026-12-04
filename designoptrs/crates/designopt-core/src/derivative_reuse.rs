//! Reconstruct Jacobians from previously evaluated finite-difference response blocks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array3, ArrayView1, ArrayView2};

use crate::{DesignOptError, Result};

/// Rebuild finite-difference Jacobians from stored response rows, without a model call.
///
/// Each derivative is the weighted sum of the stored responses divided by the physical step.
/// The weights need not sum to zero, so a nonzero constant contribution stays in the result.
/// Compensated addition and fused multiply-add residuals reduce cancellation in the sum.
///
/// Inputs:
/// - `function_values`: one response row per evaluated point, one column per output. All values are finite.
///   Each sample has one block of rows. The block starts with the shared base response when
///   `is_base_point_included` is true. The perturbation rows follow, grouped by coordinate, in coefficient order.
/// - `active_coefficients`: the base weight first (when included), then at least one perturbation weight. All finite.
/// - `step_sizes`: shape samples by design coordinates, positive and finite. Subnormal steps are valid.
///
/// Output: shape samples by outputs by design coordinates. Zero samples keep the output and coordinate widths.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for a nonfinite value or weight, no perturbation weight, a nonpositive or
///   nonfinite step, a row count that does not match the block layout, or a result too large to address.
/// - [`DesignOptError::Numerical`] when a product, a sum, or a derivative is not finite, or underflows to zero.
///   These checks guard the arithmetic domain. They do not prove derivative accuracy or smoothness.
pub fn gradient_from_function_values(
    function_values: ArrayView2<'_, f64>,
    is_base_point_included: bool,
    active_coefficients: ArrayView1<'_, f64>,
    step_sizes: ArrayView2<'_, f64>,
) -> Result<Array3<f64>> {
    let base_count = usize::from(is_base_point_included);
    if active_coefficients.len() <= base_count
        || active_coefficients.iter().any(|value| !value.is_finite())
        || function_values.iter().any(|value| !value.is_finite())
        || step_sizes
            .iter()
            .any(|value| *value <= 0.0 || !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "gradient reuse requires finite values and weights, perturbation coefficients, and positive finite steps".into(),
        ));
    }
    let perturbations = active_coefficients.len() - base_count;
    let block_size = perturbations
        .checked_mul(step_sizes.ncols())
        .and_then(|count| count.checked_add(base_count));
    if block_size.and_then(|count| count.checked_mul(step_sizes.nrows()))
        != Some(function_values.nrows())
    {
        return Err(DesignOptError::InvalidInput(
            "stored gradient response rows do not match the sample-first stencil block layout"
                .into(),
        ));
    }
    let shape = (
        step_sizes.nrows(),
        function_values.ncols(),
        step_sizes.ncols(),
    );
    if shape
        .0
        .checked_mul(shape.1)
        .and_then(|count| count.checked_mul(shape.2))
        .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "reused Jacobian exceeds addressable memory".into(),
        ));
    }
    let mut jacobian = Array3::zeros(shape);
    let mut cursor = 0;
    for sample in 0..step_sizes.nrows() {
        let base_row = cursor;
        cursor += base_count;
        for coordinate in 0..step_sizes.ncols() {
            for output in 0..function_values.ncols() {
                let mut sum = 0.0;
                let mut correction = 0.0;
                for (index, &weight) in active_coefficients.iter().enumerate() {
                    let row = if is_base_point_included && index == 0 {
                        base_row
                    } else {
                        cursor + index - base_count
                    };
                    let value = function_values[(row, output)];
                    let product = weight * value;
                    if !product.is_finite() || (product == 0.0 && weight != 0.0 && value != 0.0) {
                        return Err(DesignOptError::Numerical(format!(
                            "stored gradient product at sample {sample}, output {output}, coordinate {coordinate} is not representable"
                        )));
                    }
                    let residual = weight.mul_add(value, -product);
                    let next = sum + product;
                    correction += if sum.abs() >= product.abs() {
                        (sum - next) + product
                    } else {
                        (product - next) + sum
                    };
                    correction += residual;
                    sum = next;
                }
                let numerator = sum + correction;
                let derivative = numerator / step_sizes[(sample, coordinate)];
                if !numerator.is_finite()
                    || !derivative.is_finite()
                    || (numerator != 0.0 && derivative == 0.0)
                {
                    return Err(DesignOptError::Numerical(format!(
                        "reused gradient at sample {sample}, output {output}, coordinate {coordinate} is not finite or representable"
                    )));
                }
                jacobian[(sample, output, coordinate)] = derivative;
            }
            cursor += perturbations;
        }
    }
    Ok(jacobian)
}
