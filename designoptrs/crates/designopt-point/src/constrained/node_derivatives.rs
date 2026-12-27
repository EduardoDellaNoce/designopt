//! Counted first derivatives for continuous relaxations of mixed-integer problems.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::workflow::PointProblem;

/// Use the original coefficients for linear rows when the caller supplied no Jacobian.
pub(crate) fn with_derivatives<T>(
    linear: Option<&LinearConstraints>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    run: impl FnOnce(&mut ConstrainedCallbacks<'_>) -> Result<T>,
) -> Result<T> {
    let Some(rows) = linear.filter(|_| callbacks.jacobian.is_none()) else {
        return run(callbacks);
    };
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: rows.inequality_matrix.clone(),
            equality: rows.equality_matrix.clone(),
        })
    };
    let mut supplied = ConstrainedCallbacks {
        jacobian: Some(&mut jacobian),
        ..Default::default()
    };
    if let Some(gradient) = callbacks.gradient.as_mut() {
        supplied.gradient = Some(&mut **gradient);
    }
    run(&mut supplied)
}

/// A node check reuses the known endpoint and charges probes to the tree ledger.
fn with_calls<T>(
    problem: &mut PointProblem<'_, '_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    ledger: &EvaluationLedger,
    counts: &mut EvaluationCounts,
    run: impl FnOnce(&mut ModelCalls<'_, '_>, &PointBounds, &mut ConstrainedCallbacks<'_>) -> Result<T>,
) -> Result<T> {
    let mut empty =
        |_: ArrayView1<'_, f64>| ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0));
    let check = |constraints: &mut NonlinearConstraints<'_>| {
        let linear = constraints.linear_rows().cloned();
        let mut calls = ModelCalls {
            objective: &mut *problem.objective,
            constraints,
            ledger: ledger.clone(),
            counts: *counts,
            rejected: 0,
            clips: 0,
            budget_exhausted: false,
            latest: None,
            bound_only_checked: true,
        };
        let outcome = with_derivatives(linear.as_ref(), callbacks, |providers| {
            run(&mut calls, &problem.bounds, providers)
        });
        *counts = calls.counts;
        outcome
    };
    match problem.constraints.as_deref_mut() {
        Some(source) => check(source),
        None => check(&mut NonlinearConstraints::bound_only(&mut empty)),
    }
}

/// Estimate missing derivatives only for local decisions. A certificate requires analytic providers.
pub(crate) fn linearize(
    problem: &mut PointProblem<'_, '_>,
    point: &Array1<f64>,
    value: f64,
    residuals: &ConstraintResiduals,
    callbacks: &mut ConstrainedCallbacks<'_>,
    ledger: &EvaluationLedger,
    counts: &mut EvaluationCounts,
) -> Result<Option<ConstraintLinearization>> {
    let observation = ModelPoint {
        point: point.clone(),
        objective: value,
        residuals: residuals.clone(),
    };
    with_calls(
        problem,
        callbacks,
        ledger,
        counts,
        |calls, bounds, providers| {
            let step = crate::DEFAULT_GRADIENT_STEP;
            Ok(model_derivatives(
                calls,
                &observation,
                bounds,
                step,
                step,
                DifferenceScheme::Central,
                providers,
            )?
            .map(|derivatives| linearization_record(point, &derivatives)))
        },
    )
}

/// Check continuous first-order conditions with the winning integer assignment fixed.
pub(crate) fn check_stationarity(
    problem: &mut PointProblem<'_, '_>,
    point: &Array1<f64>,
    value: f64,
    residuals: &ConstraintResiduals,
    callbacks: &mut ConstrainedCallbacks<'_>,
    ledger: &EvaluationLedger,
    counts: &mut EvaluationCounts,
) -> Result<(OptimizationStatus, Option<StationarityEvidence>)> {
    let observation = ModelPoint {
        point: point.clone(),
        objective: value,
        residuals: residuals.clone(),
    };
    with_calls(
        problem,
        callbacks,
        ledger,
        counts,
        |calls, bounds, providers| {
            let options = ConstrainedOptions {
                max_evaluations: ledger.budget().total,
                ..Default::default()
            };
            let stationarity = StationarityOptions::default();
            let scale = CoordinateControl::Scalar(1.0);
            let check = FinalCheck::new(&options, Some(&stationarity), true, &scale, None);
            let mut status = OptimizationStatus::Converged;
            let evidence = qualify_stop(
                calls,
                Some(&observation),
                Some(&observation),
                None,
                bounds,
                &check,
                providers,
                &mut status,
                None,
                None,
            )?;
            Ok((status, evidence))
        },
    )
}
