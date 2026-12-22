//! Check the evidence shared by both equation solvers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{EquationEvaluator, EquationOptions, EquationProblem, EquationResult, residual_norm};
use crate::{EvaluationBudget, OptimizationStatus, PointBounds};
use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1, array};
use std::collections::VecDeque;
use std::time::Instant;

fn qualify(
    evaluator: &EquationEvaluator<'_>,
    point: &Array1<f64>,
    values: &Array1<f64>,
    status: OptimizationStatus,
) -> EquationResult<()> {
    evaluator.result(
        point.clone(),
        Some(values.clone()),
        Some(residual_norm(values)),
        status,
        status.as_str(),
        0,
        VecDeque::new(),
        Instant::now(),
        0,
    )
}

/// A callback stop wins at a root. Another residual vector with the same norm gives no proof.
#[test]
fn root_qualification_needs_the_observed_vector() -> Result<()> {
    let point = array![-0.5, 0.5];
    let mut residual = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
    let mut problem =
        EquationProblem::new(&mut residual, point.clone(), None, None, Default::default())?;
    let options = EquationOptions {
        residual_tolerance: 0.5,
        ..Default::default()
    };
    let mut evaluator = EquationEvaluator::new(&mut problem, &options);
    let mut values = evaluator.residual(&point)?.unwrap();
    let result = qualify(&evaluator, &point, &values, OptimizationStatus::Converged);
    assert!(result.success);
    assert_eq!(result.objective_value, Some(0.5));
    let stopped = qualify(&evaluator, &point, &values, OptimizationStatus::Stopped);
    assert_eq!(stopped.status, OptimizationStatus::Stopped);
    assert!(!stopped.success);
    values.swap(0, 1);
    let stale = qualify(&evaluator, &point, &values, OptimizationStatus::Converged);
    assert_eq!(stale.status, OptimizationStatus::Stalled);
    assert_eq!(result.final_residuals, Some(point));
    Ok(())
}

/// A blocked gradient establishes stationarity only at the design where it was checked.
#[test]
fn stationarity_requires_matching_evidence() -> Result<()> {
    let point = array![0.];
    let mut residual = |x: ArrayView1<'_, f64>| Ok(&x + 1.);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        point.clone(),
        Some(&mut jacobian),
        Some(PointBounds::new(array![0.], array![1.])?),
        Default::default(),
    )?;
    let options = EquationOptions::default();
    let mut evaluator = EquationEvaluator::new(&mut problem, &options);
    let values = evaluator.residual(&point)?.unwrap();
    evaluator.jacobian(&point, &values, false)?;
    let status = OptimizationStatus::ResidualStationary;
    let result = qualify(&evaluator, &point, &values, status);
    assert_eq!(result.status, status);
    assert_eq!(result.gradient_norm, Some(0.));
    assert!(!result.success);
    let other = array![1.];
    let other_values = evaluator.residual(&other)?.unwrap();
    let stale = qualify(&evaluator, &other, &other_values, status);
    assert_eq!(stale.status, OptimizationStatus::Stalled);
    assert_eq!(stale.gradient_norm, None);
    Ok(())
}

/// Cancellation and a tie at the tolerance must preserve the exact gradient decision.
#[test]
fn roundoff_cannot_certify_stationarity() -> Result<()> {
    let options = EquationOptions::default();
    let tolerance = options.gradient_tolerance;
    let a = 2.0_f64.powi(180);
    let b = 2.0_f64.powi(120);
    let c = 2.0_f64.powi(60);
    for (terms, expected) in [
        (array![1e16, 1., -1e16], 1.),
        (array![tolerance, 2.0_f64.powi(-82)], tolerance.next_up()),
        (array![a, b, c, 1., 1., -a, -b, -c], 2.),
    ] {
        let n = terms.len();
        let point = Array1::zeros(n);
        let mut matrix = Array2::zeros((n, n));
        matrix.column_mut(0).assign(&terms);
        let mut residual = |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + 1.);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(matrix.clone());
        let mut problem = EquationProblem::new(
            &mut residual,
            point.clone(),
            Some(&mut jacobian),
            None,
            Default::default(),
        )?;
        let mut evaluator = EquationEvaluator::new(&mut problem, &options);
        let values = evaluator.residual(&point)?.unwrap();
        let (_, norm) = evaluator.jacobian(&point, &values, false)?.unwrap();
        assert_eq!(norm, Some(expected));
        let result = qualify(
            &evaluator,
            &point,
            &values,
            OptimizationStatus::ResidualStationary,
        );
        assert_eq!(result.status, OptimizationStatus::Stalled);
    }
    Ok(())
}

/// Projection must not hide overflow or underflow of a nonzero gradient component.
#[test]
fn unrepresentable_gradient_is_unavailable_at_a_bound() -> Result<()> {
    let options = EquationOptions {
        residual_tolerance: 0.,
        ..Default::default()
    };
    for scale in [1e200, 1e-200] {
        let point = array![0.];
        let mut residual = |x: ArrayView1<'_, f64>| Ok(array![scale * (1. + x[0])]);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[scale]]);
        let mut problem = EquationProblem::new(
            &mut residual,
            point.clone(),
            Some(&mut jacobian),
            Some(PointBounds::new(array![0.], array![1.])?),
            Default::default(),
        )?;
        let mut evaluator = EquationEvaluator::new(&mut problem, &options);
        let values = evaluator.residual(&point)?.unwrap();
        let (_, norm) = evaluator.jacobian(&point, &values, false)?.unwrap();
        assert_eq!(norm, None);
        let result = qualify(
            &evaluator,
            &point,
            &values,
            OptimizationStatus::NumericalError,
        );
        assert_eq!(result.gradient_norm, None);
        assert_eq!(result.residual_norm, Some(scale));
        assert_eq!(result.status, OptimizationStatus::NumericalError);
    }
    Ok(())
}

/// A restart reserves both probes together and clears old evidence on denial.
#[test]
fn smaller_row_limit_controls_numerical_restart() -> Result<()> {
    for (budget, cap) in [(4, 5), (5, 4)] {
        let point = array![0.];
        let mut calls = 0;
        let mut residual = |x: ArrayView1<'_, f64>| {
            calls += 1;
            assert!(x[0] >= 0.);
            Ok(array![2. * x[0] + 3.])
        };
        let mut analytic = |_: ArrayView1<'_, f64>| -> Result<Array2<f64>> {
            panic!("restart must use numerical probes")
        };
        let mut problem = EquationProblem::new(
            &mut residual,
            point.clone(),
            Some(&mut analytic),
            Some(PointBounds::new(array![0.], array![1.])?),
            EvaluationBudget {
                total: Some(budget),
            },
        )?;
        let options = EquationOptions {
            max_evaluations: Some(cap),
            evaluation_batch_size: None,
            ..Default::default()
        };
        let mut evaluator = EquationEvaluator::new(&mut problem, &options);
        let values = evaluator.residual(&point)?.unwrap();
        let (matrix, norm) = evaluator.jacobian(&point, &values, true)?.unwrap();
        assert!((matrix[[0, 0]] - 2.).abs() < 1e-9);
        assert_eq!(norm, Some(0.));
        assert!(evaluator.jacobian(&point, &values, true)?.is_none());
        let result = qualify(
            &evaluator,
            &point,
            &values,
            OptimizationStatus::MaxEvaluations,
        );
        assert_eq!(calls, 3);
        assert_eq!(result.counts.objective, calls);
        assert_eq!(result.counts.objective_batches, calls);
        assert_eq!(result.counts.gradient, 2);
        assert_eq!(result.gradient_norm, None);
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    }
    Ok(())
}
