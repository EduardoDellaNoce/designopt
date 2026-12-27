//! Interpolation models for derivative-free trust-region methods.
//!
//! An affine model fits a simplex. Extra samples determine some or all of
//! the curvature. Of the quadratics that interpolate the observations,
//! Powell's update selects the smallest Hessian change in Frobenius norm.
//! The squared norm counts each off-diagonal entry twice. Packing each
//! such entry once with a factor of sqrt(2) gives the same Euclidean norm.
//!
//! Write the equations as A u + B v = f after subtracting the previous
//! curvature. A holds the constant and linear terms. B holds the quadratic
//! terms and v is the packed Hessian change. Projection onto the orthogonal
//! complement of A removes u. The shortest solution for v determines the
//! remaining equations for u. A needs full column rank and the projected
//! equations must be independent. A common coordinate scale preserves the
//! minimum-norm choice. A nearby origin limits cancellation.
//!
//! Fitting the identity gives the Lagrange polynomials. Each is one at its
//! own sample and zero at all others. Large magnitudes amplify observation
//! errors. Their maximum over the trust ball measures poisedness. A geometry
//! step moves a sample to a maximizer of its polynomial's magnitude.
//! The caller handles bounds, constraints and observations. Geometry alone
//! gives no convergence test.
//!
//! See Powell (2002, 2006, 2009) and Conn, Scheinberg and Vicente (2009),
//! *Introduction to Derivative-Free Optimization*, chapters 3–6 and 11.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::SQRT_2;

use nalgebra::{DMatrix, DVector, SVD};
use ndarray::{Array1, Array2, ArrayView1};

use crate::trust_region::more_sorensen_step;

/// Scalar model and its derivatives at the origin.
#[derive(Clone, Debug)]
pub(crate) struct Polynomial {
    pub(crate) origin: Array1<f64>,
    pub(crate) constant: f64,
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Array2<f64>,
}

impl Polynomial {
    /// Predict the change from the origin without subtracting two values.
    pub(crate) fn change(&self, step: &Array1<f64>) -> Option<f64> {
        if step.len() != self.origin.len() {
            return None;
        }
        let change = step.dot(&(&self.gradient + 0.5 * self.hessian.dot(step)));
        change.is_finite().then_some(change)
    }

    /// Evaluate the model at an absolute point.
    pub(crate) fn value(&self, point: &Array1<f64>) -> Option<f64> {
        if point.len() != self.origin.len() {
            return None;
        }
        let value = self.constant + self.change(&(point - &self.origin))?;
        value.is_finite().then_some(value)
    }

    /// Express the same polynomial about another origin.
    pub(crate) fn shifted(&self, origin: &Array1<f64>) -> Option<Self> {
        let constant = self.value(origin)?;
        let gradient = &self.gradient + self.hessian.dot(&(origin - &self.origin));
        gradient.iter().all(|x| x.is_finite()).then(|| Self {
            origin: origin.clone(),
            constant,
            gradient,
            hessian: self.hessian.clone(),
        })
    }
}

/// Form one interpolation row, with the diagonal before the strict upper triangle.
fn terms(step: ArrayView1<'_, f64>, quadratic: bool) -> DVector<f64> {
    let n = step.len();
    let count = if quadratic {
        (n + 1) * (n + 2) / 2
    } else {
        n + 1
    };
    let mut row = DVector::zeros(count);
    row[0] = 1.0;
    for i in 0..n {
        row[i + 1] = step[i];
    }
    if quadratic {
        let mut k = 2 * n + 1;
        for i in 0..n {
            row[n + 1 + i] = 0.5 * step[i] * step[i];
            for j in i + 1..n {
                row[k] = step[i] * step[j] / SQRT_2;
                k += 1;
            }
        }
    }
    row
}

/// Fit all unit data vectors together. Reject numerically dependent conditions.
fn cardinals(offsets: &Array2<f64>) -> Option<DMatrix<f64>> {
    let (m, n) = offsets.dim();
    let affine = n + 1;
    let columns = if m == affine {
        affine
    } else {
        (n + 1) * (n + 2) / 2
    };
    let mut rows = DMatrix::zeros(m, columns);
    for (i, step) in offsets.rows().into_iter().enumerate() {
        rows.row_mut(i)
            .copy_from(&terms(step, m > affine).transpose());
    }
    let identity = DMatrix::identity(m, m);
    let tolerance = f64::EPSILON * columns as f64;
    let coefficients = if m == columns {
        rows.clone().lu().solve(&identity)?
    } else {
        // The last rows of Q transpose span the left null space of A.
        let factor = rows.columns(0, affine).into_owned().qr();
        let mut transpose = identity.clone();
        factor.q_tr_mul(&mut transpose);
        let null = transpose.rows(affine, m - affine);
        let quadratic = rows.columns(affine, columns - affine);
        let projected = null * quadratic;
        let svd = SVD::try_new_unordered(projected, true, true, f64::EPSILON, 10_000)?;
        let cutoff =
            tolerance.max(svd.singular_values.max() * (columns - affine) as f64 * f64::EPSILON);
        if !svd
            .singular_values
            .iter()
            .all(|&x| x.is_finite() && x > cutoff)
        {
            return None;
        }
        let curvature = svd.solve(&null, cutoff).ok()?;
        let residual = &identity - quadratic * &curvature;
        let linear = factor
            .r()
            .solve_upper_triangular(&(transpose.rows(0, affine) * residual))?;
        let mut result = DMatrix::zeros(columns, m);
        result.rows_mut(0, affine).copy_from(&linear);
        result
            .rows_mut(affine, columns - affine)
            .copy_from(&curvature);
        result
    };
    if !coefficients
        .iter()
        .all(|x| x.is_finite() && x.abs() * tolerance < 1.0)
    {
        return None;
    }
    let errors = rows * &coefficients - identity;
    errors
        .iter()
        .all(|x| x.abs() <= tolerance.sqrt())
        .then_some(coefficients)
}

/// Scale one derivative without letting underflow erase a nonzero coefficient.
fn unscale(value: f64, scale: f64) -> Option<f64> {
    let result = value / scale;
    (result.is_finite() && (value == 0.0 || result.is_normal())).then_some(result)
}

/// Restore a packed column in the units of the given origin.
fn polynomial(column: &[f64], origin: &Array1<f64>, scale: f64) -> Option<Polynomial> {
    let n = origin.len();
    let mut gradient = Array1::zeros(n);
    let mut hessian = Array2::zeros((n, n));
    for i in 0..n {
        gradient[i] = unscale(column[1 + i], scale)?;
    }
    if column.len() > n + 1 {
        let mut k = 2 * n + 1;
        for i in 0..n {
            hessian[[i, i]] = unscale(unscale(column[n + 1 + i], scale)?, scale)?;
            for j in i + 1..n {
                let mixed = unscale(column[k], SQRT_2)?;
                hessian[[i, j]] = unscale(unscale(mixed, scale)?, scale)?;
                hessian[[j, i]] = hessian[[i, j]];
                k += 1;
            }
        }
    }
    column[0].is_finite().then(|| Polynomial {
        origin: origin.clone(),
        constant: column[0],
        gradient,
        hessian,
    })
}

/// Shared Lagrange coefficients for finite designs with one point per row.
///
/// A simplex selects an affine model. Additional points select a quadratic,
/// up to the number of independent terms. Methods return None for invalid
/// dimensions, rank loss or unreliable arithmetic. Physical derivatives
/// must fit in the normal range of double precision or be zero.
#[derive(Clone, Debug)]
pub(crate) struct InterpolationSet {
    points: Array2<f64>,
    origin: Array1<f64>,
    scale: f64,
    coefficients: DMatrix<f64>,
    age: usize,
}

impl InterpolationSet {
    /// Build the scaled interpolation equations around the trust center.
    pub(crate) fn new(points: &Array2<f64>, origin: &Array1<f64>) -> Option<Self> {
        let (m, n) = points.dim();
        if n == 0 || origin.len() != n || m < n + 1 || m > (n + 1) * (n + 2) / 2 {
            return None;
        }
        let mut offsets = points - origin;
        let scale = offsets.iter().map(|x| x.abs()).fold(0.0, f64::max);
        if scale == 0.0 || !offsets.iter().all(|x| x.is_finite()) {
            return None;
        }
        offsets /= scale;
        Some(Self {
            points: points.clone(),
            origin: origin.clone(),
            scale,
            coefficients: cardinals(&offsets)?,
            age: 0,
        })
    }

    pub(crate) fn points(&self) -> &Array2<f64> {
        &self.points
    }

    pub(crate) fn origin(&self) -> &Array1<f64> {
        &self.origin
    }

    fn underdetermined(&self) -> bool {
        self.coefficients.nrows() > self.points.nrows()
    }

    /// Fit scalar values with minimum change from a symmetric Hessian, zero by default.
    pub(crate) fn fit(
        &self,
        values: &Array1<f64>,
        previous_hessian: Option<&Array2<f64>>,
    ) -> Option<Polynomial> {
        let (m, n) = self.points.dim();
        if values.len() != m || !values.iter().all(|x| x.is_finite()) {
            return None;
        }
        if let Some(h) = previous_hessian
            && (h.dim() != (n, n) || !h.iter().all(|x| x.is_finite()) || *h != h.t())
        {
            return None;
        }

        // A common level should not leak into the derivatives through rounding.
        let mut residual = DVector::from_iterator(m, values.iter().map(|&v| v - values[0]));
        let prior = previous_hessian.filter(|_| self.underdetermined());
        if let Some(h) = prior {
            for (i, point) in self.points.rows().into_iter().enumerate() {
                let step = &point - &self.origin;
                residual[i] -= 0.5 * step.dot(&h.dot(&step));
            }
        }
        let mut column = &self.coefficients * residual;
        column[0] += values[0];
        let mut model = polynomial(column.as_slice(), &self.origin, self.scale)?;
        if let Some(h) = prior {
            model.hessian += h;
            // Removing much larger curvature can erase the original observations.
            let tolerance =
                f64::EPSILON.sqrt() * values.iter().map(|v| v.abs()).fold(0.0, f64::max);
            for (point, &value) in self.points.rows().into_iter().zip(values) {
                if (model.value(&point.to_owned())? - value).abs() > tolerance {
                    return None;
                }
            }
        }
        Some(model)
    }

    /// Return the polynomial for unit data at row index and zero elsewhere.
    pub(crate) fn lagrange(&self, index: usize) -> Option<Polynomial> {
        if index >= self.points.nrows() {
            return None;
        }
        polynomial(
            self.coefficients.column(index).as_slice(),
            &self.origin,
            self.scale,
        )
    }

    fn row(&self, point: ArrayView1<'_, f64>) -> Option<DVector<f64>> {
        if point.len() != self.origin.len() {
            return None;
        }
        let step = (&point - &self.origin) / self.scale;
        let row = terms(step.view(), self.points.nrows() > self.origin.len() + 1);
        row.iter().all(|x| x.is_finite()).then_some(row)
    }

    /// Evaluate all Lagrange polynomials at an absolute point.
    pub(crate) fn lagrange_values(&self, point: &Array1<f64>) -> Option<Array1<f64>> {
        let values = self.coefficients.tr_mul(&self.row(point.view())?);
        values
            .iter()
            .all(|x| x.is_finite())
            .then(|| Array1::from_iter(values.iter().copied()))
    }

    /// Return Powell's replacement denominators L_i² + alpha_i beta.
    ///
    /// For packed Hessian changes V, alpha_i = ||V_i||². The new curvature
    /// information gives beta = ||b - Bᵀ L||² for the candidate quadratic row b.
    /// Powell's half-squared dot product kernel halves alpha and doubles beta.
    /// A square system has no further curvature direction.
    pub(crate) fn denominators(&self, point: &Array1<f64>) -> Option<Array1<f64>> {
        let values = self.lagrange_values(point)?;
        let mut result = values.mapv(|v| v * v);
        if self.underdetermined() {
            let mut residual = self.row(point.view())?;
            for (sample, &value) in self.points.rows().into_iter().zip(&values) {
                residual.axpy(-value, &self.row(sample)?, 1.0);
            }
            let start = self.origin.len() + 1;
            let count = residual.len() - start;
            let beta = residual.rows(start, count).norm_squared();
            for (i, column) in self.coefficients.column_iter().enumerate() {
                result[i] += beta * column.rows(start, count).norm_squared();
            }
        }
        result.iter().all(|x| x.is_finite()).then_some(result)
    }

    /// Translate the Lagrange basis without changing the sample points.
    pub(crate) fn shifted(&self, origin: &Array1<f64>) -> Option<Self> {
        self.recenter(self.points.clone(), origin, self.coefficients.clone())
    }

    /// Replace one row and optionally move the center.
    ///
    /// For a square interpolation system, subtract multiples of the displaced
    /// cardinal to restore all unit conditions. This costs O(n⁴) for a full
    /// quadratic. Rebuild after a full set of updates to limit drift.
    pub(crate) fn replace(
        &self,
        index: usize,
        point: &Array1<f64>,
        origin: Option<&Array1<f64>>,
    ) -> Option<Self> {
        let (m, n) = self.points.dim();
        if index >= m || point.len() != n {
            return None;
        }
        let mut points = self.points.clone();
        points.row_mut(index).assign(point);
        let origin = origin.unwrap_or(&self.origin);
        if self.underdetermined() || self.age + 1 >= m {
            return Self::new(&points, origin);
        }

        let mut values = self.lagrange_values(point)?;
        let pivot = values[index];
        let largest = values.iter().map(|x| x.abs()).fold(1.0, f64::max);
        if pivot.abs() <= f64::EPSILON.sqrt() * largest {
            return Self::new(&points, origin);
        }
        values[index] -= 1.0;
        let displaced = self.coefficients.column(index) / pivot;
        let mut coefficients = self.coefficients.clone();
        for (mut column, &weight) in coefficients.column_iter_mut().zip(&values) {
            column.axpy(-weight, &displaced, 1.0);
        }
        self.recenter(points, origin, coefficients)
    }

    /// Shift each cardinal in normalized coordinates, then change its units.
    fn recenter(
        &self,
        points: Array2<f64>,
        origin: &Array1<f64>,
        mut coefficients: DMatrix<f64>,
    ) -> Option<Self> {
        let n = self.origin.len();
        if origin.len() != n || !origin.iter().all(|x| x.is_finite()) {
            return None;
        }
        if self.age + 1 >= points.nrows() {
            return Self::new(&points, origin);
        }
        let step = (origin - &self.origin) / self.scale;
        let scale = (&points - origin)
            .iter()
            .map(|x| x.abs())
            .fold(0.0, f64::max);
        let ratio = scale / self.scale;
        if !ratio.is_normal() {
            return Self::new(&points, origin);
        }
        let zero = Array1::zeros(n);
        for mut column in coefficients.column_iter_mut() {
            if column.len() == n + 1 {
                for i in 0..n {
                    column[0] += step[i] * column[1 + i];
                    column[1 + i] *= ratio;
                }
                continue;
            }
            let shifted = polynomial(column.as_slice(), &zero, 1.0)?.shifted(&step)?;
            column[0] = shifted.constant;
            for i in 0..n {
                column[1 + i] = shifted.gradient[i] * ratio;
            }
            for value in &mut column.as_mut_slice()[n + 1..] {
                *value *= ratio * ratio;
            }
        }
        if !coefficients
            .iter()
            .all(|x| x.abs() * f64::EPSILON.sqrt() < 1.0)
        {
            return Self::new(&points, origin);
        }
        Some(Self {
            points,
            origin: origin.clone(),
            scale,
            coefficients,
            age: self.age + 1,
        })
    }

    /// Maximize the absolute cardinal by testing both signs on the unit ball.
    fn extremum(&self, index: usize, radius: f64) -> Option<(Array1<f64>, f64)> {
        if index >= self.points.nrows() || !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let ratio = radius / self.scale;
        let zero = Array1::zeros(self.origin.len());
        let mut model = polynomial(self.coefficients.column(index).as_slice(), &zero, 1.0)?;
        model.gradient *= ratio;
        model.hessian *= ratio;
        model.hessian *= ratio;
        if self.points.nrows() == self.origin.len() + 1 {
            let length = norm(&model.gradient);
            let value = model.constant.abs() + length;
            if !value.is_finite() || length == 0.0 {
                return None;
            }
            let direction = model.gradient / length;
            let sign = if model.constant < 0.0 { -1.0 } else { 1.0 };
            return Some((direction * (sign * radius), value));
        }
        let mut best_step = zero;
        let mut best_value = model.constant.abs();
        for sign in [-1.0, 1.0] {
            let step =
                more_sorensen_step(&(&model.hessian * sign), &(&model.gradient * sign), 1.0)?;
            let value = model.value(&step)?.abs();
            if value > best_value {
                best_step = step;
                best_value = value;
            }
        }
        Some((best_step * radius, best_value))
    }

    /// Recover the absolute point. Reject steps lost to coordinate rounding.
    pub(crate) fn geometry_point(&self, index: usize, radius: f64) -> Option<Array1<f64>> {
        let (step, _) = self.extremum(index, radius)?;
        let mut point = &self.origin + &step;
        if !point.iter().all(|x| x.is_finite()) {
            return None;
        }
        if norm(&(&point - &self.origin)) > radius {
            round_inward(&mut point, &self.origin);
            let actual = &point - &self.origin;
            let length = norm(&actual);
            if length > radius {
                // The secular solve itself can exceed the ball by a few
                // rounding units. Leave room for summing the new length.
                let margin = 4.0 * point.len() as f64 * f64::EPSILON;
                point = &self.origin + actual * ((radius / length) * (1.0 - margin));
                if norm(&(&point - &self.origin)) > radius {
                    round_inward(&mut point, &self.origin);
                }
            }
        }
        let actual = &point - &self.origin;
        (norm(&actual) <= radius && norm(&(actual - step)) <= f64::EPSILON.sqrt() * radius)
            .then_some(point)
    }

    /// Largest cardinal magnitude on the ball, optionally for a single row.
    #[cfg(test)]
    pub(crate) fn poisedness(&self, radius: f64, index: Option<usize>) -> Option<f64> {
        if let Some(i) = index {
            return Some(self.extremum(i, radius)?.1);
        }
        let mut largest = 0.0_f64;
        for i in 0..self.points.nrows() {
            largest = largest.max(self.extremum(i, radius)?.1);
        }
        Some(largest)
    }
}

fn norm(vector: &Array1<f64>) -> f64 {
    vector.iter().copied().fold(0.0, f64::hypot)
}

fn round_inward(point: &mut Array1<f64>, origin: &Array1<f64>) {
    for (x, &center) in point.iter_mut().zip(origin) {
        if *x > center {
            *x = x.next_down();
        } else if *x < center {
            *x = x.next_up();
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/interpolation_models.rs"]
mod tests;
