//! Choose alphaBB shifts and rebuild supporting planes from original observations.
//!
//! The estimate uses the same counted callbacks as the local solves. Only
//! interval enclosures can justify convexity. Even then the shifted objective
//! and derivatives of the numerical optimizer have rounded. The proof starts
//! again from the original observations, adding the shift in exact arithmetic.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};
use num_traits::ToPrimitive;

use super::IntervalHessians;
use super::relaxation::{signed_jacobians, signed_residuals, signed_tolerances};
use crate::constrained::{ConstraintLinearization, ConstraintResiduals, ConstraintTolerances};
use crate::evaluation::objective_channel;
use crate::intervals::{Interval, estimate_hessian_bounds, hessian_eigenvalue_bounds};
use crate::nonlinear_branch_and_bound::{exact, tangent_bound, upward};
use crate::programming::LinearConstraints;
use crate::workflow::PointProblem;
use crate::{EvaluationCounts, EvaluationLedger, PointBounds};

/// Evaluate one Hessian stencil. Reserve each channel before it starts.
fn stencil(
    problem: &mut PointProblem<'_, '_>,
    points: ArrayView2<'_, f64>,
    ledger: &EvaluationLedger,
) -> Result<Array2<f64>> {
    let n = points.nrows();
    let mut batch = ledger
        .reserve(n, 0)
        .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
    let objective = objective_channel(problem.objective, points, &mut batch)?;
    let Some(source) = problem
        .constraints
        .as_deref_mut()
        .filter(|c| c.linear_rows().is_none())
    else {
        return Ok(objective.insert_axis(ndarray::Axis(1)));
    };
    let mut batch = ledger
        .reserve(0, n)
        .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
    let residuals = source.evaluate_channel(points, &mut batch)?;
    let mut values = Array2::zeros((
        n,
        1 + source.tolerances.inequality.len() + source.tolerances.equality.len(),
    ));
    values.column_mut(0).assign(&objective);
    for (mut row, residual) in values.outer_iter_mut().zip(residuals) {
        for (out, &value) in row
            .iter_mut()
            .skip(1)
            .zip(residual.inequality.iter().chain(&residual.equality))
        {
            *out = value;
        }
    }
    Ok(values)
}

/// Half the negative curvature rounds up even when the division underflows.
fn alpha(lower: f64) -> f64 {
    if !lower.is_finite() || lower >= 0.0 {
        return 0.0;
    }
    let shift = -lower / 2.0;
    if 2.0 * shift < -lower {
        shift.next_up()
    } else {
        shift
    }
}

/// One coefficient for each signed function. None means a denied stencil.
pub(super) fn shifts(
    node: &mut PointProblem<'_, '_>,
    probes: &PointBounds,
    callback: &mut Option<&mut IntervalHessians<'_>>,
    ledger: &EvaluationLedger,
    counts: &mut EvaluationCounts,
) -> Result<Option<(Array1<f64>, bool)>> {
    let (ni, ne) = node
        .constraints
        .as_ref()
        .filter(|c| c.linear_rows().is_none())
        .map_or((0, 0), |c| {
            (c.tolerances.inequality.len(), c.tolerances.equality.len())
        });
    let limits = if let Some(provider) = callback {
        let intervals = node
            .bounds
            .lower()
            .iter()
            .zip(node.bounds.upper())
            .map(|(&l, &u)| Interval::new(l, u))
            .collect::<Result<Vec<_>>>()?;
        *counts.analytic_hessian.get_or_insert(0) += 1;
        let matrices = provider(&intervals)?;
        matrices
            .iter()
            .map(|matrix| hessian_eigenvalue_bounds(matrix.view(), Some(intervals.len())))
            .collect::<Result<Vec<_>>>()?
    } else {
        let estimates = estimate_hessian_bounds(
            |points| stencil(node, points, ledger),
            probes.lower().view(),
            probes.upper().view(),
        );
        if ledger.exhausted() {
            return Ok(None);
        }
        estimates?
    };
    if limits.len() != 1 + ni + ne {
        return Err(DesignOptError::InvalidInput(
            "interval_hessians must return one matrix per objective and nonlinear row".into(),
        ));
    }
    counts.hessian += 1;
    let mut rigorous = limits.iter().all(|h| h.bound_rigorous);
    // The least eigenvalue of -H is the negative of the largest eigenvalue of H.
    let mut coefficients = Array1::from_iter(
        limits
            .iter()
            .map(|h| alpha(h.lower))
            .chain(limits[1 + ni..].iter().map(|h| alpha(-h.upper))),
    );
    // Both the quadratic correction and its first derivatives must fit in f64.
    let widths = node.bounds.lengths();
    let peak = widths.iter().map(|w| (w / 2.0).powi(2)).sum::<f64>();
    let scale = widths.iter().copied().fold(peak, f64::max);
    for shift in &mut coefficients {
        if *shift > 0.0 && !(*shift * scale).is_finite() {
            *shift = 0.0;
            rigorous = false;
        }
    }
    Ok(Some((coefficients, rigorous)))
}

/// Lower the intercept by the worst error of each rounded slope over the full box.
fn support(
    bounds: &PointBounds,
    point: ArrayView1<'_, f64>,
    value: f64,
    mut gradient: ArrayViewMut1<'_, f64>,
    alpha: f64,
) -> Option<f64> {
    if alpha == 0.0 {
        return Some(value);
    }
    if !value.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut constant = exact(value);
    let shift = exact(alpha);
    for (i, slope) in gradient.iter_mut().enumerate() {
        let x = exact(point[i]);
        let left = exact(bounds.lower()[i]) - &x;
        let right = exact(bounds.upper()[i]) - x;
        constant += &shift * &left * &right;
        let corrected = exact(*slope) - &shift * (&left + &right);
        *slope = corrected.to_f64().filter(|v| v.is_finite())?;
        let error = corrected - exact(*slope);
        constant += (&error * left).min(error * right);
    }
    upward(-constant).map(|bound| -bound)
}

/// Check planes on the original box, including directions fixed only for local probes.
pub(super) fn checked_bound(
    bounds: &PointBounds,
    value: f64,
    residuals: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
    mut derivatives: ConstraintLinearization,
    linear: Option<&LinearConstraints>,
    shifts: &Array1<f64>,
) -> (Option<f64>, bool) {
    let point = derivatives.point.view();
    let Some(objective) = support(
        bounds,
        point,
        value,
        derivatives.objective_gradient.view_mut(),
        shifts[0],
    ) else {
        return (None, false);
    };
    if linear.is_some() || shifts.len() == 1 {
        return tangent_bound(
            bounds,
            objective,
            residuals,
            tolerances,
            &derivatives,
            linear,
        );
    }
    let mut signed = signed_residuals(residuals);
    let limits = signed_tolerances(tolerances);
    let jacobian = signed_jacobians(
        &derivatives.inequality_jacobian,
        &derivatives.equality_jacobian,
    );
    derivatives.inequality_jacobian = jacobian.inequality;
    derivatives.equality_jacobian = jacobian.equality;
    for (i, row) in derivatives.inequality_jacobian.outer_iter_mut().enumerate() {
        let Some(intercept) = support(bounds, point, signed.inequality[i], row, shifts[1 + i])
        else {
            return (None, false);
        };
        signed.inequality[i] = intercept;
    }
    tangent_bound(bounds, objective, &signed, &limits, &derivatives, None)
}
