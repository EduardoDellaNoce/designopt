//! Hypervolume of a set of minimized objective vectors up to a reference point.
//!
//! The hypervolume of a Pareto archive is the measure of the objective-space region that the
//! archive dominates and that the reference point bounds. A larger value means a front that is
//! closer to the ideal point or that covers more of the tradeoff. It is the success measure of the
//! hypervolume target stop of `pareto_search`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};
use serde::Serialize;

/// A hypervolume target: stop a Pareto search when its archive dominates at least `target`.
///
/// Both values are given together. `reference_point` holds one finite value per objective, and
/// `target` is a positive finite measure in the product of the objective units.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HypervolumeTarget {
    /// Finite reference point, one value per minimized objective. Rows that are not strictly
    /// better than it in every objective add no measure.
    pub reference_point: Array1<f64>,
    /// Positive finite hypervolume that ends the search with `ObjectiveThreshold`.
    pub target: f64,
}

impl HypervolumeTarget {
    /// Check a nonempty finite reference point and a positive finite target.
    /// Return an input error otherwise. The objective count is checked when the archive is known.
    pub fn validate(&self) -> Result<()> {
        if self.reference_point.is_empty()
            || self.reference_point.iter().any(|value| !value.is_finite())
            || !self.target.is_finite()
            || self.target <= 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "a hypervolume target needs a nonempty finite reference point and a positive finite target"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Return the hypervolume that the rows of `objectives` dominate up to `reference`.
///
/// Inputs: one minimized objective vector per row (finite values, at least one column), and one
/// finite reference value per column. Zero rows are valid and give zero.
/// Output: `Some(value)` with `value >= 0`, or `None` when the value is unavailable: a distance or
/// the measure overflows the floating-point range, or a scaled distance, a slice product, or the
/// measure falls below the normal range, where measure can be lost. A row with any value at or
/// above its reference value adds no measure.
/// Errors: an input error for a nonfinite value, zero columns, or a reference of another width.
///
/// Behavior: each row `y` dominates the box of points `z` with `y_j <= z_j <= r_j` for every
/// objective `j`. The result is the measure of the union of these boxes. It is exact as an
/// algorithm (no sampling). Its floating-point value has the rounding of ordinary sums and
/// products.
///
/// Theory: with the distances `a_ij = r_j - y_ij`, every box becomes `[0, a_i]`.
/// - Two objectives: sort the rows by `a_i1`, largest first. The union is a staircase, so the
///   measure is the sum of `a_i1 * (a_i2 - h)` over rows that raise the running height `h`.
/// - More objectives: hypervolume by slicing objectives (HSO). Sort the rows by the last distance,
///   largest first. Between two successive last distances, the cross-section is the union of the
///   boxes of the rows above the slice, which is an `(m-1)`-objective hypervolume. The work grows
///   at most like `n^(m-1)` for `n` rows and `m` objectives.
///
/// Scaling: before any product, each objective's distances are multiplied by one power of two, so
/// that the largest distance of every objective lies in `[1, 2)`. A power-of-two scale is exact.
/// The scaled measure is at most `2^m`, so no intermediate cross-section overflows, and objectives
/// with very different units do not underflow because of their units alone. The scaling cannot
/// help a distance more than about `2^1022` times smaller than the largest distance of its
/// objective, or a slice product below the normal range: such a contribution would be lost or
/// rounded without a bound, so the function returns `None` instead of a value that is too small.
/// Tradeoff: a front with one such extreme row gives `None`, even when that row adds a negligible
/// share. The final value multiplies the scaled measure by the product of the scales, which is
/// exact while the result is a normal double; a result outside the normal range gives `None`.
pub fn pareto_hypervolume(
    objectives: ArrayView2<'_, f64>,
    reference: ArrayView1<'_, f64>,
) -> Result<Option<f64>> {
    let columns = objectives.ncols();
    if columns == 0
        || reference.len() != columns
        || objectives.iter().any(|value| !value.is_finite())
        || reference.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "hypervolume needs finite objective rows and one finite reference value per column"
                .into(),
        ));
    }
    // Distances to the reference point of the rows that dominate it strictly in every objective.
    let mut distances: Vec<Vec<f64>> = objectives
        .rows()
        .into_iter()
        .filter(|row| {
            row.iter()
                .zip(reference)
                .all(|(value, limit)| value < limit)
        })
        .map(|row| {
            row.iter()
                .zip(reference)
                .map(|(value, limit)| limit - value)
                .collect()
        })
        .collect();
    if distances.is_empty() {
        return Ok(Some(0.0));
    }
    // A finite difference of finite values can still overflow, for example 1e308 - (-1e308).
    if distances.iter().flatten().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    // Scale each objective exactly by a power of two so that its largest distance lies in [1, 2).
    let mut total_exponent = 0_i64;
    for column in 0..columns {
        let largest = distances
            .iter()
            .map(|row| row[column])
            .fold(0.0_f64, f64::max);
        let exponent = binary_exponent(largest);
        total_exponent += i64::from(exponent);
        for row in &mut distances {
            row[column] = scale_by_power_of_two(row[column], -exponent);
        }
    }
    if distances
        .iter()
        .flatten()
        .any(|value| *value < f64::MIN_POSITIVE)
    {
        return Ok(None);
    }
    let Some(scaled) = sliced_hypervolume(&mut distances, columns) else {
        return Ok(None);
    };
    let exponent = i32::try_from(total_exponent).unwrap_or(if total_exponent > 0 {
        i32::MAX
    } else {
        i32::MIN
    });
    let value = scale_by_power_of_two(scaled, exponent);
    Ok(value.is_normal().then_some(value))
}

/// Return the measure of the union of the boxes `[0, row]` over the first `columns` coordinates.
/// Rows hold positive scaled distances. The order of `rows` changes during the computation.
/// Return `None` when a positive slice product falls below the normal range, because its
/// contribution can be lost.
fn sliced_hypervolume(rows: &mut [Vec<f64>], columns: usize) -> Option<f64> {
    if rows.is_empty() {
        return Some(0.0);
    }
    if columns == 1 {
        return Some(rows.iter().map(|row| row[0]).fold(0.0, f64::max));
    }
    if columns == 2 {
        // Staircase sweep along the first objective, in decreasing order of the first distance.
        rows.sort_by(|first, second| second[0].total_cmp(&first[0]));
        let mut height = 0.0_f64;
        let mut area = 0.0;
        for row in rows.iter() {
            if row[1] > height {
                let slice = row[0] * (row[1] - height);
                if slice < f64::MIN_POSITIVE {
                    return None;
                }
                area += slice;
                height = row[1];
            }
        }
        return Some(area);
    }
    let last = columns - 1;
    // Largest last distance first. Equal values keep their input order.
    rows.sort_by(|first, second| second[last].total_cmp(&first[last]));
    // Slice: rows 0..=k lie above the level of row k + 1, so they form the cross-section there.
    let mut volume = 0.0;
    for k in 0..rows.len() {
        let upper = rows[k][last];
        let lower = rows.get(k + 1).map_or(0.0, |row| row[last]);
        let thickness = upper - lower;
        if thickness > 0.0 {
            let mut section: Vec<Vec<f64>> = rows[..=k].to_vec();
            let slice = thickness * sliced_hypervolume(&mut section, last)?;
            if slice < f64::MIN_POSITIVE {
                return None;
            }
            volume += slice;
        }
    }
    Some(volume)
}

/// Return the exponent `e` with `2^e <= value < 2^(e+1)` for a positive finite value.
fn binary_exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // A subnormal value is mantissa * 2^-1074.
        let mantissa = bits & ((1_u64 << 52) - 1);
        -1074 + (63 - mantissa.leading_zeros() as i32)
    } else {
        biased - 1023
    }
}

/// Multiply `value` by `2^exponent`. Each step uses an exact power of two, and every step moves in
/// the same direction, so the product is exact whenever the result is a normal double.
fn scale_by_power_of_two(mut value: f64, mut exponent: i32) -> f64 {
    while exponent > 1000 {
        value *= 2.0_f64.powi(1000);
        exponent -= 1000;
    }
    while exponent < -1000 {
        value *= 2.0_f64.powi(-1000);
        exponent += 1000;
    }
    value * 2.0_f64.powi(exponent)
}
