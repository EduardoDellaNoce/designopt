//! Bounds from supporting planes of a convex relaxation.
//!
//! A linear program proposes nonnegative weights. We check the resulting
//! affine function on the original node in exact rational arithmetic.
//! This separates the strength of the proposed bound from its validity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::PointBounds;
use crate::constrained::{ConstraintLinearization, ConstraintResiduals, ConstraintTolerances};
use crate::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use ndarray::{Array1, Array2, ArrayView1};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

pub(crate) use crate::exact_bounds::{checked_gaps, exact, upward};

pub(crate) fn affine_residual(
    row: ArrayView1<'_, f64>,
    point: ArrayView1<'_, f64>,
    rhs: f64,
) -> BigRational {
    let mut residual = -exact(rhs);
    for (&a, &x) in row.iter().zip(point) {
        if a != 0.0 {
            residual += exact(a) * exact(x);
        }
    }
    residual
}

/// Recompute the coefficient rows before cancellation can hide a violation.
pub(crate) fn linear_feasible(
    linear: Option<&LinearConstraints>,
    point: ArrayView1<'_, f64>,
    tolerances: &ConstraintTolerances,
) -> bool {
    let Some(linear) = linear else {
        return true;
    };
    for (i, row) in linear.inequality_matrix.outer_iter().enumerate() {
        if affine_residual(row, point, linear.inequality_rhs[i]) > exact(tolerances.inequality[i]) {
            return false;
        }
    }
    for (i, row) in linear.equality_matrix.outer_iter().enumerate() {
        if affine_residual(row, point, linear.equality_rhs[i]).abs() > exact(tolerances.equality[i])
        {
            return false;
        }
    }
    true
}

/// Correct a rounded feasible observation when exact arithmetic reveals a violation.
/// None means that its magnitude cannot be represented as a finite upper bound.
pub(crate) fn checked_linear_witness(
    linear: Option<&LinearConstraints>,
    point: ArrayView1<'_, f64>,
    tolerances: &ConstraintTolerances,
    mut witness: ConstraintResiduals,
) -> Option<ConstraintResiduals> {
    if let Some(linear) = linear
        && witness.feasible(tolerances).ok()?
    {
        for (i, row) in linear.inequality_matrix.outer_iter().enumerate() {
            let residual = affine_residual(row, point, linear.inequality_rhs[i]);
            if residual > exact(tolerances.inequality[i]) {
                witness.inequality[i] = upward(residual)?;
            }
        }
        for (i, row) in linear.equality_matrix.outer_iter().enumerate() {
            let residual = affine_residual(row, point, linear.equality_rhs[i]);
            if residual.abs() > exact(tolerances.equality[i]) {
                let magnitude = upward(residual.abs())?;
                witness.equality[i] = if residual.is_negative() {
                    -magnitude
                } else {
                    magnitude
                };
            }
        }
    }
    Some(witness)
}

/// Each equality gives two signed inequalities with the same tolerance.
struct Planes<'a> {
    bounds: &'a PointBounds,
    point: &'a Array1<f64>,
    rows: Array2<f64>,
    excess: Vec<BigRational>,
}

impl Planes<'_> {
    /// Evaluate the affine function at its lowest corner. Infinite descent
    /// leaves the bound unavailable, even when the slope is very small.
    fn minimum(
        &self,
        value: f64,
        gradient: &Array1<f64>,
        weights: Option<&Array1<f64>>,
    ) -> Option<f64> {
        let mut constant = exact(value);
        let mut slope: Vec<_> = gradient.iter().copied().map(exact).collect();
        if let Some(weights) = weights {
            if weights.len() != self.excess.len() || !weights.iter().all(|w| w.is_finite()) {
                return None;
            }
            for (i, &w) in weights.iter().enumerate() {
                if w <= 0.0 {
                    continue;
                }
                let weight = exact(w);
                constant += &weight * &self.excess[i];
                for (j, &a) in self.rows.row(i).iter().enumerate() {
                    if a != 0.0 {
                        slope[j] += &weight * exact(a);
                    }
                }
            }
        }
        for (j, coefficient) in slope.into_iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let end = if coefficient.is_positive() {
                self.bounds.lower()[j]
            } else {
                self.bounds.upper()[j]
            };
            if !end.is_finite() {
                return None;
            }
            constant += coefficient * (exact(end) - exact(self.point[j]));
        }
        upward(-constant).map(|bound| -bound)
    }

    /// The proposal uses displacements from the tangent point. No proof
    /// depends on the rounded coefficients of this linear program.
    fn propose(&self, gradient: &Array1<f64>) -> Option<crate::programming::ProgramResult> {
        let n = self.point.len();
        let bounds = ProgramBounds::new(
            self.bounds.lower() - self.point,
            self.bounds.upper() - self.point,
        )
        .ok()?;
        let rhs = self
            .excess
            .iter()
            .map(|r| (-r).to_f64())
            .collect::<Option<Vec<_>>>()?;
        let program = LinearProgram {
            linear: gradient.clone(),
            constant: 0.0,
            bounds,
            constraints: LinearConstraints {
                inequality_matrix: self.rows.clone(),
                inequality_rhs: Array1::from_vec(rhs),
                ..LinearConstraints::empty(n)
            },
            integer_variables: Vec::new(),
        };
        solve_linear_program(
            &program,
            &SimplexOptions {
                retain_history: false,
                retain_tableau: false,
                ..Default::default()
            },
        )
        .ok()
    }
}

/// Return a checked lower bound and whether a combination of rows excludes the entire box.
/// Known linear rows must precede nonlinear rows in each group.
pub(crate) fn tangent_bound(
    bounds: &PointBounds,
    value: f64,
    residuals: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
    derivatives: &ConstraintLinearization,
    linear: Option<&LinearConstraints>,
) -> (Option<f64>, bool) {
    let point = &derivatives.point;
    let gradient = &derivatives.objective_gradient;
    if !value.is_finite()
        || !point
            .iter()
            .chain(gradient)
            .chain(&derivatives.inequality_jacobian)
            .chain(&derivatives.equality_jacobian)
            .chain(&residuals.inequality)
            .chain(&residuals.equality)
            .all(|x| x.is_finite())
    {
        return (None, false);
    }
    let ni = residuals.inequality.len();
    let ne = residuals.equality.len();
    let mut rows = Array2::zeros((ni + 2 * ne, point.len()));
    let mut excess = vec![BigRational::zero(); rows.nrows()];
    for (i, &observed) in residuals.inequality.iter().enumerate() {
        let mut row = derivatives.inequality_jacobian.row(i);
        let mut residual = exact(observed);
        if let Some(source) = linear.filter(|c| i < c.inequality_rhs.len()) {
            row = source.inequality_matrix.row(i);
            residual = affine_residual(row, point.view(), source.inequality_rhs[i]);
        }
        rows.row_mut(i).assign(&row);
        excess[i] = residual - exact(tolerances.inequality[i]);
    }
    for (i, &observed) in residuals.equality.iter().enumerate() {
        let mut row = derivatives.equality_jacobian.row(i);
        let mut residual = exact(observed);
        if let Some(source) = linear.filter(|c| i < c.equality_rhs.len()) {
            row = source.equality_matrix.row(i);
            residual = affine_residual(row, point.view(), source.equality_rhs[i]);
        }
        let tolerance = exact(tolerances.equality[i]);
        rows.row_mut(ni + i).assign(&row);
        rows.row_mut(ni + ne + i).assign(&(-&row));
        excess[ni + i] = &residual - &tolerance;
        excess[ni + ne + i] = -residual - tolerance;
    }
    let planes = Planes {
        bounds,
        point,
        rows,
        excess,
    };
    let plain = planes.minimum(value, gradient, None);
    if planes.excess.is_empty() {
        return (plain, false);
    }
    let Some(proposal) = planes.propose(gradient) else {
        return (plain, false);
    };
    if let Some(proof) = proposal.infeasibility_certificate
        && planes
            .minimum(
                0.0,
                &Array1::zeros(point.len()),
                Some(&proof.inequality_multipliers),
            )
            .is_some_and(|x| x > 0.0)
    {
        return (None, true);
    }
    let dual = planes.minimum(value, gradient, Some(&proposal.inequality_multipliers));
    (if dual > plain { dual } else { plain }, false)
}
