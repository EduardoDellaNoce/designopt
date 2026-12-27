//! Cubic radial basis interpolation for a scalar response.
//!
//! The interpolant adds an affine tail to a weighted sum of cubed distances.
//! With K holding the cubed distances and P the rows `[1, x]`, the equations are
//! `K w + P b = y` and `Pᵀ w = 0`. The latter removes affine trends from
//! the radial weights. Distinct points that span the design space give a
//! unique solution. Nearly coincident points can make the system singular
//! at working precision.
//!
//! Changing observation i changes weight i by the same amount times entry
//! (i, i) of the inverse system. Setting that weight to zero gives the fit
//! without observation i. Thus the weight divided by the inverse diagonal
//! gives the signed leave-one-out error. A direct refit checks doubtful
//! folds where this division could amplify roundoff.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

pub(crate) struct RadialBasis {
    centers: Array2<f64>,
    weights: Array1<f64>,
    tail: Array1<f64>,
    /// Observation minus prediction without that row, or +inf for an unavailable fold.
    pub(crate) loo_errors: Array1<f64>,
}

fn cubed_distance(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let squared = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    squared.sqrt().powi(3)
}

impl RadialBasis {
    /// Predict one response per row in the training coordinate system.
    pub(crate) fn predict(&self, points: ArrayView2<'_, f64>) -> Array1<f64> {
        Array1::from_iter(points.rows().into_iter().map(|point| {
            let radial = self
                .centers
                .rows()
                .into_iter()
                .zip(&self.weights)
                .map(|(center, weight)| cubed_distance(point, center) * weight)
                .sum::<f64>();
            let linear = point
                .iter()
                .zip(self.tail.iter().skip(1))
                .map(|(x, b)| x * b)
                .sum::<f64>();
            radial + linear + self.tail[0]
        }))
    }
}

struct Solution {
    coefficients: DVector<f64>,
    diagonal: Vec<f64>,
    offset: f64,
}

/// Solve for the centered coefficients and the inverse with one factorization.
fn solve_system(system: &DMatrix<f64>, values: ArrayView1<'_, f64>) -> Option<Solution> {
    let size = system.nrows();
    // The intercept absorbs this offset. The closest value to zero in the
    // response range reduces cancellation without risking subtraction overflow.
    let low = values.fold(f64::INFINITY, |x, &y| x.min(y));
    let high = values.fold(f64::NEG_INFINITY, |x, &y| x.max(y));
    let offset = 0.0_f64.clamp(low, high);
    let mut rhs = DMatrix::zeros(size, size + 1);
    for (i, &value) in values.iter().enumerate() {
        rhs[(i, 0)] = value - offset;
    }
    for i in 0..size {
        rhs[(i, i + 1)] = 1.0;
    }
    let solution = system.clone().lu().solve(&rhs)?;
    if !solution.iter().all(|x| x.is_finite()) {
        return None;
    }
    // A one-norm condition number this large can consume every significant digit.
    let norm = system
        .column_iter()
        .map(|col| col.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let inverse_norm = solution
        .column_iter()
        .skip(1)
        .map(|col| col.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    if norm * inverse_norm * (size as f64 * f64::EPSILON) >= 1.0 {
        return None;
    }
    Some(Solution {
        coefficients: solution.column(0).into_owned(),
        diagonal: (0..values.len()).map(|i| solution[(i, i + 1)]).collect(),
        offset,
    })
}

/// Fit finite values at scaled rows in the free coordinates.
/// Returns `None` if the system is numerically singular or a coefficient overflows.
pub(crate) fn fit_radial_basis(
    points: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
) -> Option<RadialBasis> {
    let (count, dimension) = points.dim();
    if count <= dimension || !values.iter().all(|y| y.is_finite()) {
        return None;
    }
    let size = count + dimension + 1;
    let affine = DMatrix::from_fn(count, dimension + 1, |i, j| {
        if j == 0 { 1.0 } else { points[(i, j - 1)] }
    });
    let mut system = DMatrix::zeros(size, size);
    for i in 0..count {
        for j in 0..i {
            let distance = cubed_distance(points.row(i), points.row(j));
            system[(i, j)] = distance;
            system[(j, i)] = distance;
        }
        for j in 0..=dimension {
            system[(i, count + j)] = affine[(i, j)];
            system[(count + j, i)] = affine[(i, j)];
        }
    }
    let solution = solve_system(&system, values)?;
    let coefficients = solution.coefficients.as_slice();
    let mut model = RadialBasis {
        centers: points.to_owned(),
        weights: Array1::from_iter(coefficients[..count].iter().copied()),
        tail: Array1::from_iter(coefficients[count..].iter().copied()),
        loo_errors: Array1::from_elem(count, f64::INFINITY),
    };
    model.tail[0] += solution.offset;
    if !model.tail[0].is_finite() {
        return None;
    }
    if count == dimension + 1 {
        return Some(model);
    }

    // Leverage near one means the row almost determines an affine direction.
    // Refit before the ratio loses half its significant digits.
    let basis = affine.qr().q();
    let threshold = (size as f64 * f64::EPSILON).sqrt();
    for i in 0..count {
        let leverage = basis.row(i).norm_squared();
        let error = if 1.0 - leverage > threshold && solution.diagonal[i] > threshold {
            model.weights[i] / solution.diagonal[i]
        } else {
            let keep: Vec<_> = (0..size).filter(|&j| j != i).collect();
            let reduced = DMatrix::from_fn(size - 1, size - 1, |r, c| system[(keep[r], keep[c])]);
            let targets = values.select(ndarray::Axis(0), &keep[..count - 1]);
            let Some(fold) = solve_system(&reduced, targets.view()) else {
                continue;
            };
            // Restoring a large intercept before subtracting can erase the error.
            let prediction = keep
                .iter()
                .zip(fold.coefficients.iter())
                .map(|(&j, b)| system[(i, j)] * b)
                .sum::<f64>();
            (values[i] - fold.offset) - prediction
        };
        if error.is_finite() {
            model.loo_errors[i] = error;
        }
    }
    Some(model)
}

#[cfg(test)]
#[path = "../tests/unit/radial_basis.rs"]
mod tests;
