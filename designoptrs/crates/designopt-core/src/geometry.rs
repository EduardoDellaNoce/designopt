//! Box measures, box coordinates, affine rank, and rotated ellipsoids.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde::Serialize;

use crate::{DesignBox, DesignOptError, Result};

impl DesignBox {
    /// Return the box measure: the product of the side lengths.
    ///
    /// The product is accumulated in binary fractions and exponents, so very wide and very thin sides can
    /// compensate. A fixed coordinate gives zero. A final underflow gives zero.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Numerical`] when the final measure exceeds the `f64` range.
    pub fn measure(&self) -> Result<f64> {
        let value = box_measure(self, 1.0, None, None)?;
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "box measure exceeds the float64 range".into(),
            ));
        }
        Ok(value)
    }

    /// Map rows of unit coordinates in `[0, 1]` to physical box coordinates of the same shape.
    ///
    /// Unit values zero and one give the exact bounds, and fixed coordinates stay exact.
    /// Convex interpolation `(1 - u) * lower + u * upper` avoids an overflowing width between bounds of opposite sign.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when the column count differs from the box dimension,
    /// or when a value is not finite or lies outside `[0, 1]`.
    pub fn interpolate(&self, unit_samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if unit_samples.ncols() != self.dimension()
            || unit_samples
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0 || *value > 1.0)
        {
            return Err(DesignOptError::InvalidInput(
                "box interpolation requires dimension-matching finite coordinates in [0, 1]".into(),
            ));
        }
        let mut points = unit_samples.to_owned();
        for ((_, column), value) in points.indexed_iter_mut() {
            *value = self.interpolate_coordinate(column, *value);
        }
        Ok(points)
    }

    /// Map one unit coordinate in `[0, 1]` of a valid `column` to its physical value.
    /// The caller validates the column and the unit value. This is the per-coordinate rule of [`Self::interpolate`].
    pub(crate) fn interpolate_coordinate(&self, column: usize, unit: f64) -> f64 {
        let lower = self.lower()[column];
        let upper = self.upper()[column];
        let value = if unit == 0.0 || lower == upper {
            lower
        } else if unit == 1.0 {
            upper
        } else if lower.is_sign_positive() == upper.is_sign_positive() {
            lower + unit * (upper - lower)
        } else {
            (1.0 - unit) * lower + unit * upper
        };
        value.clamp(lower, upper)
    }

    /// Map rows of physical coordinates to unit box coordinates `(value - lower) / (upper - lower)`.
    ///
    /// Points outside the box give values outside `[0, 1]`. The output has the input shape.
    /// A fixed coordinate maps to zero at the fixed value and to positive infinity elsewhere.
    /// Scaled differences recover values whose unscaled difference or width overflows.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] when the column count differs from the box dimension or a value is not finite.
    /// - [`DesignOptError::Numerical`] when a unit coordinate of a nonfixed coordinate is not finite,
    ///   or underflows to zero away from the lower bound.
    pub fn unit_coordinates(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_samples(samples, self.dimension())?;
        let mut unit = samples.to_owned();
        for ((_, column), value) in unit.indexed_iter_mut() {
            let lower = self.lower()[column];
            let upper = self.upper()[column];
            *value = if lower == upper {
                if *value == lower { 0.0 } else { f64::INFINITY }
            } else {
                fraction(*value, lower, upper)?
            };
        }
        Ok(unit)
    }

    /// Return inclusive box membership and the largest normalized signed face violation of each row.
    ///
    /// The score of a coordinate is `max(-u, u - 1)` for its unit coordinate `u`, so a nonpositive row score
    /// satisfies all faces. A fixed coordinate scores its absolute difference from the fixed value.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] when the column count differs from the box dimension or a value is not finite.
    /// - [`DesignOptError::Numerical`] when a unit coordinate or a face violation is not representable.
    pub fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<(Array1<bool>, Array1<f64>)> {
        validate_samples(samples, self.dimension())?;
        let inside = self.contains(samples)?;
        let mut scores = Array1::from_elem(samples.nrows(), f64::NEG_INFINITY);
        for ((row, column), &value) in samples.indexed_iter() {
            let lower = self.lower()[column];
            let upper = self.upper()[column];
            let deficit = if lower == upper {
                (value - lower).abs()
            } else {
                let unit = fraction(value, lower, upper)?;
                (-unit).max(unit - 1.0)
            };
            if !deficit.is_finite() {
                return Err(DesignOptError::Numerical(
                    "box face violation is not representable as a finite value".into(),
                ));
            }
            scores[row] = scores[row].max(deficit);
        }
        Ok((inside, scores))
    }

    /// Return an owned two-row matrix with lower bounds first and upper bounds second.
    pub fn as_array(&self) -> Array2<f64> {
        let mut bounds = Array2::zeros((2, self.dimension()));
        bounds.row_mut(0).assign(self.lower());
        bounds.row_mut(1).assign(self.upper());
        bounds
    }
}

/// Return the weighted box measure `factor * product((width / reference_width).powf(weight))`.
///
/// `factor` is finite and nonnegative. `weights` holds one positive finite entry, which broadcasts,
/// or one entry per coordinate. Omitted weights are one. An omitted `reference` uses the physical widths.
/// A fixed coordinate or a zero factor gives zero after all inputs are validated.
/// Each width is split into a binary fraction and an integer exponent, and the exponents are summed separately.
/// Very wide and very thin sides therefore compensate without intermediate overflow.
/// A final overflow gives positive infinity, and a final underflow gives zero.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when the factor is negative or not finite, when a weight is not positive and
/// finite, when the weight count is neither one nor the dimension, when the reference dimension differs, when a
/// reference width is not positive, or when a weighted side-length exponent exceeds the `f64` range.
pub fn box_measure(
    bounds: &DesignBox,
    factor: f64,
    weights: Option<ArrayView1<'_, f64>>,
    reference: Option<&DesignBox>,
) -> Result<f64> {
    if !factor.is_finite()
        || factor < 0.0
        || weights.is_some_and(|values| {
            (values.len() != 1 && values.len() != bounds.dimension())
                || values
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0)
        })
        || reference.is_some_and(|other| {
            other.dimension() != bounds.dimension()
                || other
                    .lower()
                    .iter()
                    .zip(other.upper())
                    .any(|(low, high)| low >= high)
        })
    {
        return Err(DesignOptError::InvalidInput("box measure needs a nonnegative finite factor, positive finite weights, and positive matching reference widths".into()));
    }
    if factor == 0.0
        || bounds
            .lower()
            .iter()
            .zip(bounds.upper())
            .any(|(low, high)| low == high)
    {
        return Ok(0.0);
    }
    if weights.is_none_or(|values| values.iter().all(|value| *value == 1.0)) {
        return Ok(unit_weight_box_measure(bounds, factor, reference));
    }
    let (mut fraction, initial_exponent) = binary_fraction(factor);
    let mut exponent_terms = vec![initial_exponent as f64];
    for coordinate in 0..bounds.dimension() {
        let (mut width_fraction, mut width_exponent) =
            binary_width(bounds.lower()[coordinate], bounds.upper()[coordinate]);
        if let Some(other) = reference {
            let (reference_fraction, reference_exponent) =
                binary_width(other.lower()[coordinate], other.upper()[coordinate]);
            let (ratio, correction) = binary_fraction(width_fraction / reference_fraction);
            width_fraction = ratio;
            width_exponent += correction - reference_exponent;
        }
        let weight = weights.map_or(1.0, |values| {
            values[if values.len() == 1 { 0 } else { coordinate }]
        });
        if weight == 1.0 {
            exponent_terms.push(width_exponent as f64);
        } else {
            let exponent = weight * (width_fraction.log2() + width_exponent as f64);
            if !exponent.is_finite() {
                return Err(DesignOptError::InvalidInput(
                    "a weighted side-length exponent exceeds the float64 range".into(),
                ));
            }
            exponent_terms.push(exponent.floor());
            width_fraction = (exponent - exponent.floor()).exp2();
        }
        let (product, correction) = binary_fraction(fraction * width_fraction);
        fraction = product;
        exponent_terms.push(correction as f64);
    }
    // Scaling the integer terms first permits enormous opposite exponents to cancel without overflow.
    // Error-free two-sum updates retain small integer corrections next to those large terms.
    let scale = 2.0_f64.powi(-1023);
    let mut expansion: Vec<f64> = Vec::new();
    for term in exponent_terms {
        let mut carry = term * scale;
        let mut next = Vec::with_capacity(expansion.len() + 1);
        for partial in expansion {
            let total = carry + partial;
            let virtual_partial = total - carry;
            let error = (carry - (total - virtual_partial)) + (partial - virtual_partial);
            if error != 0.0 {
                next.push(error);
            }
            carry = total;
        }
        next.push(carry);
        expansion = next;
    }
    let scaled_exponent: f64 = expansion.iter().sum();
    if scaled_exponent > 1024.0 * scale {
        return Ok(f64::INFINITY);
    }
    if scaled_exponent < -1075.0 * scale {
        return Ok(0.0);
    }
    let exponent = (scaled_exponent * 2.0_f64.powi(1023)) as i32;
    let value = if exponent > 1023 {
        (fraction * 2.0_f64.powi(1023)) * 2.0
    } else if exponent < -1022 {
        (fraction * 2.0_f64.powi(exponent + 1074)) * f64::from_bits(1)
    } else {
        fraction * 2.0_f64.powi(exponent)
    };
    Ok(value)
}

/// Return one scaled box measure per row of `lower` and `upper` bounds.
///
/// `lower` and `upper` have equal `(box_count, dimension)` shapes with `dimension >= 1`. Zero rows are valid.
/// `factors` holds one finite nonnegative entry, which broadcasts, or one entry per row. Omitted factors are one.
/// Each entry equals [`box_measure`] with unit weights and no reference, bit for bit.
/// A fixed coordinate or a zero factor gives zero. A final overflow gives positive infinity.
/// A final underflow gives zero or a rounded subnormal value.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when the shapes differ, the dimension is zero, a factor is negative or not
/// finite, the factor count is neither one nor the row count, or a row is not a valid [`DesignBox`].
/// Factors are validated even when there are zero rows.
pub fn box_volumes(
    lower: ArrayView2<'_, f64>,
    upper: ArrayView2<'_, f64>,
    factors: Option<ArrayView1<'_, f64>>,
) -> Result<Array1<f64>> {
    if lower.dim() != upper.dim() || lower.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "batch box bounds must have equal shapes and a positive coordinate dimension".into(),
        ));
    }
    if factors.is_some_and(|values| {
        (values.len() != 1 && values.len() != lower.nrows())
            || values
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
    }) {
        return Err(DesignOptError::InvalidInput(
            "batch box factors must be finite and nonnegative, with one entry or one per row"
                .into(),
        ));
    }
    let mut volumes = Array1::zeros(lower.nrows());
    for row in 0..lower.nrows() {
        let bounds = DesignBox::new(lower.row(row).to_owned(), upper.row(row).to_owned())?;
        let factor = factors.map_or(1.0, |values| {
            values[if values.len() == 1 { 0 } else { row }]
        });
        volumes[row] = box_measure(&bounds, factor, None, None)?;
    }
    Ok(volumes)
}

/// Measure positive widths with unit weights after validating a positive factor and optional positive reference widths.
/// Preserve the general path's width division, fraction multiplication, and final floating-point scaling order.
/// Only the sum of integer binary exponents changes representation; this path needs no heap storage.
fn unit_weight_box_measure(bounds: &DesignBox, factor: f64, reference: Option<&DesignBox>) -> f64 {
    let (mut fraction, initial_exponent) = binary_fraction(factor);
    let mut exponent = i128::from(initial_exponent);
    // At most 2*n+1 i32 terms enter the sum. Supported Rust targets have at most 64-bit usize.
    // Even with n=usize::MAX, every prefix has magnitude below 2^96, so i128 cannot overflow.
    for coordinate in 0..bounds.dimension() {
        let (mut width_fraction, mut width_exponent) =
            binary_width(bounds.lower()[coordinate], bounds.upper()[coordinate]);
        if let Some(other) = reference {
            let (reference_fraction, reference_exponent) =
                binary_width(other.lower()[coordinate], other.upper()[coordinate]);
            let (ratio, correction) = binary_fraction(width_fraction / reference_fraction);
            width_fraction = ratio;
            width_exponent += correction - reference_exponent;
        }
        exponent += i128::from(width_exponent);
        let (product, correction) = binary_fraction(fraction * width_fraction);
        fraction = product;
        exponent += i128::from(correction);
    }
    if exponent > 1024 {
        return f64::INFINITY;
    }
    if exponent < -1075 {
        return 0.0;
    }
    let exponent = exponent as i32;
    if exponent > 1023 {
        (fraction * 2.0_f64.powi(1023)) * 2.0
    } else if exponent < -1022 {
        (fraction * 2.0_f64.powi(exponent + 1074)) * f64::from_bits(1)
    } else {
        fraction * 2.0_f64.powi(exponent)
    }
}

/// Split a positive finite number into a fraction in `[0.5,1)` and an integer binary exponent.
fn binary_fraction(value: f64) -> (f64, i32) {
    if value < f64::MIN_POSITIVE {
        let (fraction, exponent) = binary_fraction(value * 2.0_f64.powi(54));
        return (fraction, exponent - 54);
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1022;
    (
        f64::from_bits((bits & ((1_u64 << 52) - 1)) | (1022_u64 << 52)),
        exponent,
    )
}

/// Split a positive endpoint difference without forming an overflowing opposite-sign width.
fn binary_width(lower: f64, upper: f64) -> (f64, i32) {
    let width = upper - lower;
    if width.is_finite() {
        return binary_fraction(width);
    }
    let scale = lower.abs().max(upper.abs());
    let (scale_fraction, scale_exponent) = binary_fraction(scale);
    let (fraction, exponent) = binary_fraction((upper / scale - lower / scale) * scale_fraction);
    (fraction, exponent + scale_exponent)
}

/// Return the strict and the relaxed bounding box of the included rows of a point matrix.
///
/// `labels` holds one Boolean per row and selects the included rows. Omitted labels include every row.
/// The strict box spans the coordinate extrema of the included rows.
/// Each relaxed face moves out to the nearest excluded row whose other coordinates lie inside the strict box.
/// When no such row exists, the face moves to the extremum of all rows in that coordinate.
/// The test ignores the current coordinate, so an excluded row far outside another face cannot limit this face.
/// A relaxed face can contain excluded rows. The relaxed box is geometric evidence from the data, not a guarantee.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when the matrix is empty or has a value that is not finite,
/// when the label count differs from the row count, or when no row is included.
pub fn bounding_boxes(
    samples: ArrayView2<'_, f64>,
    labels: Option<ArrayView1<'_, bool>>,
) -> Result<(DesignBox, DesignBox)> {
    if samples.nrows() == 0
        || samples.ncols() == 0
        || samples.iter().any(|value| !value.is_finite())
        || labels.is_some_and(|values| values.len() != samples.nrows())
    {
        return Err(DesignOptError::InvalidInput(
            "bounding boxes require a finite nonempty matrix and one optional label per row".into(),
        ));
    }
    let included = |row: usize| labels.is_none_or(|values| values[row]);
    if !(0..samples.nrows()).any(included) {
        return Err(DesignOptError::InvalidInput(
            "bounding boxes require at least one included point".into(),
        ));
    }
    let mut lower = Array1::from_elem(samples.ncols(), f64::INFINITY);
    let mut upper = Array1::from_elem(samples.ncols(), f64::NEG_INFINITY);
    let mut data_lower = lower.clone();
    let mut data_upper = upper.clone();
    for ((row, coordinate), &value) in samples.indexed_iter() {
        data_lower[coordinate] = data_lower[coordinate].min(value);
        data_upper[coordinate] = data_upper[coordinate].max(value);
        if included(row) {
            lower[coordinate] = lower[coordinate].min(value);
            upper[coordinate] = upper[coordinate].max(value);
        }
    }
    let mut relaxed_lower = data_lower;
    let mut relaxed_upper = data_upper;
    // For each row, count the coordinates outside the strict box and keep one such coordinate.
    // A row projects into the strict box along `coordinate` when every other coordinate is inside:
    // no coordinate is outside, or the only outside coordinate is `coordinate` itself.
    let outside: Vec<(usize, usize)> = samples
        .rows()
        .into_iter()
        .map(|point| {
            let mut count = 0;
            let mut last = 0;
            for (other, value) in point.iter().enumerate() {
                if !(lower[other]..=upper[other]).contains(value) {
                    count += 1;
                    last = other;
                }
            }
            (count, last)
        })
        .collect();
    for coordinate in 0..samples.ncols() {
        let mut below: Option<f64> = None;
        let mut above: Option<f64> = None;
        for (point, &(count, last)) in samples.rows().into_iter().zip(&outside) {
            let in_projection = count == 0 || (count == 1 && last == coordinate);
            if !in_projection {
                continue;
            }
            let value = point[coordinate];
            if value < lower[coordinate] {
                below = Some(below.map_or(value, |current| current.max(value)));
            } else if value > upper[coordinate] {
                above = Some(above.map_or(value, |current| current.min(value)));
            }
        }
        if let Some(value) = below {
            relaxed_lower[coordinate] = value;
        }
        if let Some(value) = above {
            relaxed_upper[coordinate] = value;
        }
    }
    Ok((
        DesignBox::new(lower, upper)?,
        DesignBox::new(relaxed_lower, relaxed_upper)?,
    ))
}

/// Return the largest face displacement between two boxes, in unit coordinates of `domain`.
///
/// A zero value means identical bounds. Scaled unit coordinates keep an overflowing domain width
/// between bounds of opposite sign from hiding a nonzero change.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] when the dimensions differ, or when a fixed domain coordinate
///   does not match both boxes exactly.
/// - [`DesignOptError::Numerical`] when a displacement is not representable.
pub fn box_relative_change(
    first: &DesignBox,
    second: &DesignBox,
    domain: &DesignBox,
) -> Result<f64> {
    if first.dimension() != domain.dimension() || second.dimension() != domain.dimension() {
        return Err(DesignOptError::InvalidInput(
            "relative box change requires equal dimensions".into(),
        ));
    }
    let mut change: f64 = 0.0;
    for column in 0..domain.dimension() {
        let lower = domain.lower()[column];
        let upper = domain.upper()[column];
        if lower == upper {
            if first.lower()[column] != lower
                || first.upper()[column] != lower
                || second.lower()[column] != lower
                || second.upper()[column] != lower
            {
                return Err(DesignOptError::InvalidInput(
                    "boxes must agree with fixed domain coordinates".into(),
                ));
            }
            continue;
        }
        for (a, b) in [
            (first.lower()[column], second.lower()[column]),
            (first.upper()[column], second.upper()[column]),
        ] {
            let difference = a - b;
            let width = upper - lower;
            let normalized = if difference.is_finite() && width.is_finite() {
                difference.abs() / width
            } else {
                let scale = lower.abs().max(upper.abs()).max(a.abs()).max(b.abs());
                let scaled_difference = if difference.is_finite() {
                    difference / scale
                } else {
                    a / scale - b / scale
                };
                (scaled_difference / (upper / scale - lower / scale)).abs()
            };
            if !normalized.is_finite() || (a != b && normalized == 0.0) {
                return Err(DesignOptError::Numerical(
                    "relative box displacement is not representable".into(),
                ));
            }
            change = change.max(normalized);
        }
    }
    Ok(change)
}

/// Return the affine rank of a point matrix: the number of independent directions that its rows span.
///
/// `points` holds one finite point per row in `d >= 1` columns. Zero rows are allowed.
/// The result is `Some(rank)` with `rank` in `[0, d]`, or `None` when the rank is unavailable.
/// `None` is never zero: zero is the rank of no point and of one repeated point.
///
/// The affine rank is the dimension of the smallest affine subspace (a point, a line, a plane, and so
/// on) that contains every row. The offsets from any one point span the directions of that subspace, so the
/// affine rank equals the matrix rank of the offsets. The singular value decomposition (SVD) computes the
/// singular values with a rounding error of about `eps * s_max` times a factor that grows with the matrix size.
/// A smaller singular value describes a direction that the arithmetic cannot tell apart from zero, so it does
/// not count. A full-dimensional convex hull needs points whose affine rank equals `d`.
///
/// The rank is decided in three cases:
/// 1. No row: rank 0.
/// 2. One column: the length `max - min` decides. A length that is not finite gives None. Otherwise the rank
///    is 1 when `min < max` and 0 when all points are equal. No tolerance is needed.
/// 3. More columns: the offsets `x_i - x_0` from the first row and their singular values `s`. An offset or a
///    singular value that is not finite gives None. The rank is the count of `s_k > (max(rows, d) * eps) * s_max`,
///    with the machine epsilon `eps = f64::EPSILON`. The small factor comes first, so a finite `s_max` cannot
///    overflow the product.
///
/// # Limits
///
/// - Finite offsets can still give an infinite singular value. For example, the row `(0, 0)`, ten rows
///   `(8e307, 0)`, and the row `(0, 8e307)` have finite offsets, but the first singular value
///   `sqrt(10) * 8e307` exceeds the float64 range. The rank would come out too low, so it is None instead.
/// - The tolerance grows with the row count, so repeated points can lower the rank of a thin set. At the
///   tolerance boundary, the choice of the first row can also change the result.
/// - The coordinates are not scaled. Coordinates with strongly different units can hide a small independent
///   direction. Scale the coordinates first when their units differ.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when `points` has zero columns or an entry that is not finite.
pub fn compute_affine_rank(points: ArrayView2<'_, f64>) -> Result<Option<usize>> {
    let (rows, dimension) = points.dim();
    if dimension == 0 {
        return Err(DesignOptError::InvalidInput(
            "points must have at least one coordinate".into(),
        ));
    }
    if points.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput("points must be finite".into()));
    }
    if rows == 0 {
        return Ok(Some(0));
    }
    if dimension == 1 {
        let column = points.column(0);
        let lowest = column.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // The length can overflow; an infinite length makes the rank unavailable.
        if !(highest - lowest).is_finite() {
            return Ok(None);
        }
        return Ok(Some(usize::from(lowest < highest)));
    }
    let offsets = DMatrix::from_fn(rows, dimension, |i, j| points[[i, j]] - points[[0, j]]);
    if offsets.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    let singular_values = offsets.svd(false, false).singular_values;
    if singular_values.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    let largest = singular_values.iter().copied().fold(0.0_f64, f64::max);
    // The small factor comes first, so a finite largest singular value cannot overflow.
    let tolerance = (rows.max(dimension) as f64 * f64::EPSILON) * largest;
    Ok(Some(
        singular_values
            .iter()
            .filter(|value| **value > tolerance)
            .count(),
    ))
}

/// An ellipsoid with a finite center, positive finite semi-axis lengths, and an orthonormal rotation.
///
/// The rotation maps local principal-axis coordinates to global coordinates, so column `k` is the
/// direction of semi-axis `k`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Ellipsoid {
    center: Array1<f64>,
    semi_axes: Array1<f64>,
    rotation: Array2<f64>,
}

impl Ellipsoid {
    /// Construct an ellipsoid from a center, semi-axis lengths, and a square local-to-global rotation matrix.
    ///
    /// Zero-dimensional geometry is valid. Every sample with no coordinates then has squared radius zero.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when the lengths differ, a center or rotation entry is not finite,
    /// a semi-axis is not positive and finite, or a column inner product differs from the identity by more than `1e-12`.
    pub fn new(center: Array1<f64>, semi_axes: Array1<f64>, rotation: Array2<f64>) -> Result<Self> {
        let dimension = center.len();
        if semi_axes.len() != dimension
            || rotation.dim() != (dimension, dimension)
            || center
                .iter()
                .chain(rotation.iter())
                .any(|value| !value.is_finite())
            || semi_axes
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "ellipsoid requires finite dimension-matching geometry and positive semi-axes"
                    .into(),
            ));
        }
        for first in 0..dimension {
            for second in 0..dimension {
                let product: f64 = rotation
                    .column(first)
                    .iter()
                    .zip(rotation.column(second).iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let expected = if first == second { 1.0 } else { 0.0 };
                if !product.is_finite() || (product - expected).abs() > 1e-12 {
                    return Err(DesignOptError::InvalidInput(
                        "ellipsoid rotation must have orthonormal columns".into(),
                    ));
                }
            }
        }
        Ok(Self {
            center,
            semi_axes,
            rotation,
        })
    }

    /// Return the number of spatial coordinates.
    pub fn dimension(&self) -> usize {
        self.center.len()
    }

    /// Return the finite center vector without copying it.
    pub fn center(&self) -> &Array1<f64> {
        &self.center
    }

    /// Return the positive finite semi-axis vector without copying it.
    pub fn semi_axes(&self) -> &Array1<f64> {
        &self.semi_axes
    }

    /// Return the orthonormal local-to-global rotation matrix without copying it.
    pub fn rotation(&self) -> &Array2<f64> {
        &self.rotation
    }

    /// Return the normalized squared radius of each sample row.
    ///
    /// Each sample is centered, rotated into local coordinates, and divided by the semi-axes.
    /// The result is the sum of the squared local coordinates: below one is inside, and one is on the boundary.
    /// This path needs no inverse-square matrix, so it works for semi-axes where [`Self::quadratic_form`] fails.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] when the column count differs from the dimension or a value is not finite.
    /// - [`DesignOptError::Numerical`] when a squared radius is not finite.
    pub fn normalized_radius_squared(&self, samples: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        validate_samples(samples, self.dimension())?;
        let mut radii = Array1::zeros(samples.nrows());
        for (row_index, row) in samples.rows().into_iter().enumerate() {
            let mut norm: f64 = 0.0;
            for local in 0..self.dimension() {
                let mut value = 0.0;
                for global in 0..self.dimension() {
                    value += (row[global] - self.center[global]) * self.rotation[(global, local)];
                }
                norm = norm.hypot(value / self.semi_axes[local]);
            }
            let squared = norm * norm;
            if !squared.is_finite() {
                return Err(DesignOptError::Numerical(format!(
                    "normalized squared radius is not finite at sample {row_index}"
                )));
            }
            radii[row_index] = squared;
        }
        Ok(radii)
    }

    /// Return membership labels and the scores `radius^2 - 1` for sample rows.
    ///
    /// A row is inside when its score is at most `tolerance`. The tolerance does not change the scores.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when `tolerance` is negative or not finite,
    /// and the errors of [`Self::normalized_radius_squared`].
    pub fn classify(
        &self,
        samples: ArrayView2<'_, f64>,
        tolerance: f64,
    ) -> Result<(Array1<bool>, Array1<f64>)> {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "ellipsoid tolerance must be finite and nonnegative".into(),
            ));
        }
        let scores = self
            .normalized_radius_squared(samples)?
            .mapv(|value| value - 1.0);
        let labels = scores.mapv(|value| value <= tolerance);
        Ok((labels, scores))
    }

    /// Return the positive-definite matrix `rotation * diag(1 / semi_axes^2) * rotation.transpose()`.
    ///
    /// The quadratic form of this matrix on `x - center` is the normalized squared radius.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Numerical`] when an inverse squared semi-axis underflows to zero or is not finite,
    /// or when a matrix entry is not finite.
    pub fn quadratic_form(&self) -> Result<Array2<f64>> {
        let inverse_squared = self.semi_axes.mapv(|axis| (1.0 / axis).powi(2));
        if inverse_squared
            .iter()
            .any(|value| !value.is_finite() || *value == 0.0)
        {
            return Err(DesignOptError::Numerical(
                "inverse squared ellipsoid axes are not representable as positive finite values"
                    .into(),
            ));
        }
        let mut matrix = Array2::<f64>::zeros((self.dimension(), self.dimension()));
        for ((first, second), value) in matrix.indexed_iter_mut() {
            *value = (0..self.dimension())
                .map(|axis| {
                    self.rotation[(first, axis)]
                        * inverse_squared[axis]
                        * self.rotation[(second, axis)]
                })
                .sum();
            if !value.is_finite() {
                return Err(DesignOptError::Numerical(
                    "ellipsoid quadratic form is not representable as finite values".into(),
                ));
            }
        }
        Ok(matrix)
    }

    /// Return the ellipsoid volume. Zero dimensions give one.
    ///
    /// The unit-ball volume recurrence and a logarithmic semi-axis product avoid intermediate overflow.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Numerical`] when the volume overflows or underflows to zero.
    pub fn volume(&self) -> Result<f64> {
        let dimension = self.dimension();
        let mut log_ball = if dimension.is_multiple_of(2) {
            0.0
        } else {
            2.0_f64.ln()
        };
        for current in (if dimension.is_multiple_of(2) { 2 } else { 3 }..=dimension).step_by(2) {
            log_ball += (2.0 * std::f64::consts::PI / current as f64).ln();
        }
        let volume = (log_ball + self.semi_axes.iter().map(|axis| axis.ln()).sum::<f64>()).exp();
        if !volume.is_finite() || volume == 0.0 {
            return Err(DesignOptError::Numerical(
                "ellipsoid volume is not representable as a positive finite value".into(),
            ));
        }
        Ok(volume)
    }
}

/// Construct a two-dimensional ellipse rotated counterclockwise by `theta` radians.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when `center` does not have two entries, `theta` is not finite,
/// or [`Ellipsoid::new`] rejects the geometry.
pub fn ellipse_2d(center: Array1<f64>, semi_axes: Array1<f64>, theta: f64) -> Result<Ellipsoid> {
    if center.len() != 2 || !theta.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "ellipse requires two center coordinates and a finite rotation angle".into(),
        ));
    }
    let (sine, cosine) = theta.sin_cos();
    Ellipsoid::new(center, semi_axes, array![[cosine, -sine], [sine, cosine]])
}

/// Construct a three-dimensional ellipsoid rotated by `alpha`, `beta`, and `gamma` radians about x, y, and z.
///
/// The x rotation applies first and the z rotation last: the rotation matrix is `Rz * Ry * Rx`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when `center` does not have three entries, an angle is not finite,
/// or [`Ellipsoid::new`] rejects the geometry.
pub fn ellipsoid_3d(
    center: Array1<f64>,
    semi_axes: Array1<f64>,
    alpha: f64,
    beta: f64,
    gamma: f64,
) -> Result<Ellipsoid> {
    if center.len() != 3 || [alpha, beta, gamma].iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "ellipsoid requires three center coordinates and finite rotation angles".into(),
        ));
    }
    let (sa, ca) = alpha.sin_cos();
    let (sb, cb) = beta.sin_cos();
    let (sg, cg) = gamma.sin_cos();
    let rx = array![[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
    let ry = array![[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
    let rz = array![[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];
    Ellipsoid::new(center, semi_axes, rz.dot(&ry).dot(&rx))
}

/// Construct a circle from two center coordinates and a positive finite radius.
///
/// # Errors
///
/// The errors of [`ellipse_2d`].
pub fn circle_2d(center: Array1<f64>, radius: f64) -> Result<Ellipsoid> {
    ellipse_2d(center, Array1::from_elem(2, radius), 0.0)
}

/// Construct a sphere from three center coordinates and a positive finite radius.
///
/// # Errors
///
/// The errors of [`ellipsoid_3d`].
pub fn sphere_3d(center: Array1<f64>, radius: f64) -> Result<Ellipsoid> {
    ellipsoid_3d(center, Array1::from_elem(3, radius), 0.0, 0.0, 0.0)
}

/// Validate finite sample values and a specific matrix width before geometry arithmetic.
fn validate_samples(samples: ArrayView2<'_, f64>, dimension: usize) -> Result<()> {
    if samples.ncols() != dimension || samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "geometry samples must be finite with dimension-matching width".into(),
        ));
    }
    Ok(())
}

/// Normalize a finite coordinate between distinct finite bounds, with overflow-safe scaled differences.
fn fraction(value: f64, lower: f64, upper: f64) -> Result<f64> {
    if value == lower {
        return Ok(0.0);
    }
    if value == upper {
        return Ok(1.0);
    }
    let difference = value - lower;
    let width = upper - lower;
    let normalized = if difference.is_finite() && width.is_finite() {
        difference / width
    } else {
        let scale = value.abs().max(lower.abs()).max(upper.abs());
        let scaled_difference = if difference.is_finite() {
            difference / scale
        } else {
            value / scale - lower / scale
        };
        scaled_difference / (upper / scale - lower / scale)
    };
    if !normalized.is_finite() || (value != lower && normalized == 0.0) {
        return Err(DesignOptError::Numerical(
            "unit box coordinate is not representable as a finite value".into(),
        ));
    }
    Ok(normalized)
}
