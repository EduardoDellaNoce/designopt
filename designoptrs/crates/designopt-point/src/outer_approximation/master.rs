//! Build the linear master in the original coordinates and one cost coordinate.
//!
//! Every row has the form `a @ x + b t <= rhs`. The cost coefficient b is
//! minus one for objective cuts and zero for constraint cuts. Rounding the
//! right-hand side upward can weaken a bound, but keeps feasible designs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::PointBounds;
use crate::constrained::{ConstraintLinearization, ConstraintResiduals, ConstraintTolerances};
use crate::nonlinear_branch_and_bound::{affine_residual, exact, upward};
use crate::programming::{LinearConstraints, LinearProgram, ProgramBounds};
use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1};
use num_rational::BigRational;

#[derive(Default)]
pub(super) struct Cuts {
    rows: Vec<Vec<f64>>,
    rhs: Vec<f64>,
}

impl Cuts {
    /// Identical left sides need only their tightest right side.
    fn add(&mut self, slope: ArrayView1<'_, f64>, cost: f64, rhs: BigRational) -> Option<()> {
        let limit = upward(rhs)?;
        let mut row = slope.to_vec();
        row.push(cost);
        if let Some(i) = self.rows.iter().position(|old| *old == row) {
            self.rhs[i] = self.rhs[i].min(limit);
        } else {
            self.rows.push(row);
            self.rhs.push(limit);
        }
        Some(())
    }

    /// Keep known linear coefficients even if evaluating a dot product lost precision.
    pub(super) fn linear(
        &mut self,
        source: &LinearConstraints,
        tolerances: &ConstraintTolerances,
    ) -> Option<()> {
        for (i, row) in source.inequality_matrix.outer_iter().enumerate() {
            self.add(
                row,
                0.0,
                exact(source.inequality_rhs[i]) + exact(tolerances.inequality[i]),
            )?;
        }
        for (i, row) in source.equality_matrix.outer_iter().enumerate() {
            let rhs = exact(source.equality_rhs[i]);
            let allowance = exact(tolerances.equality[i]);
            self.add(row, 0.0, &allowance + &rhs)?;
            self.add((-&row).view(), 0.0, allowance - rhs)?;
        }
        Some(())
    }

    /// Recompute each offset from the same observation as the derivatives.
    pub(super) fn tangents(
        &mut self,
        objective: f64,
        residuals: &ConstraintResiduals,
        derivatives: &ConstraintLinearization,
        tolerances: &ConstraintTolerances,
        linear: Option<&LinearConstraints>,
    ) -> Option<()> {
        let point = derivatives.point.view();
        let gradient = derivatives.objective_gradient.view();
        if !objective.is_finite()
            || point
                .iter()
                .chain(gradient)
                .chain(&derivatives.inequality_jacobian)
                .chain(&derivatives.equality_jacobian)
                .chain(&residuals.inequality)
                .chain(&residuals.equality)
                .any(|x| !x.is_finite())
        {
            return None;
        }
        self.add(gradient, -1.0, affine_residual(gradient, point, objective))?;
        let ni = linear.map_or(0, |c| c.inequality_rhs.len());
        let ne = linear.map_or(0, |c| c.equality_rhs.len());
        for i in ni..residuals.inequality.len() {
            let slope = derivatives.inequality_jacobian.row(i);
            let offset = affine_residual(slope, point, residuals.inequality[i]);
            self.add(slope, 0.0, exact(tolerances.inequality[i]) + offset)?;
        }
        for i in ne..residuals.equality.len() {
            let slope = derivatives.equality_jacobian.row(i);
            let offset = affine_residual(slope, point, residuals.equality[i]);
            let allowance = exact(tolerances.equality[i]);
            self.add(slope, 0.0, &allowance + &offset)?;
            self.add((-&slope).view(), 0.0, allowance - offset)?;
        }
        Some(())
    }

    /// Minimize the extra cost variable, retaining the original integer restrictions.
    pub(super) fn program(
        &self,
        bounds: &PointBounds,
        integers: &[usize],
    ) -> Result<LinearProgram> {
        let n = bounds.dimension();
        let mut lower = bounds.lower().to_vec();
        let mut upper = bounds.upper().to_vec();
        lower.push(f64::NEG_INFINITY);
        upper.push(f64::INFINITY);
        let mut linear = Array1::zeros(n + 1);
        linear[n] = 1.0;
        Ok(LinearProgram {
            linear,
            constant: 0.0,
            integer_variables: integers.to_vec(),
            bounds: ProgramBounds::new(Array1::from_vec(lower), Array1::from_vec(upper))?,
            constraints: LinearConstraints {
                inequality_matrix: Array2::from_shape_fn((self.rows.len(), n + 1), |(i, j)| {
                    self.rows[i][j]
                }),
                inequality_rhs: Array1::from_vec(self.rhs.clone()),
                ..LinearConstraints::empty(n + 1)
            },
        })
    }
}
