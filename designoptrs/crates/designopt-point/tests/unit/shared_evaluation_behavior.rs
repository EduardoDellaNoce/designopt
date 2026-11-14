//! Protect numerical stationarity and scalar callback accounting at the shared boundary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::PointBounds;
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::evaluation::projected_gradient_norm;
use crate::evaluation::{CountedObjective, CountedScalar, Objective};
use designopt_core::{DesignOptError, Result};
use ndarray::{ArrayView1, ArrayView2, array};

/// An interior derivative keeps its units even when a clipped unit step would be tiny.
#[test]
fn narrow_interior_domain_does_not_certify_nonstationary_gradient() {
    let bounds = PointBounds::new(array![0.0], array![1e-12]).expect("valid narrow interval");
    let point = array![0.5e-12];
    let gradient = array![2.0];
    assert_eq!(projected_gradient_norm(&point, &gradient, &bounds), 2.0);
    assert_eq!(
        projected_gradient_norm(&array![0.0], &gradient, &bounds),
        0.0
    );
    assert!(projected_gradient_norm(&point, &array![f64::NAN], &bounds).is_nan());
}

/// Refresh callback counts without erasing completed derivative work or analytic availability.
#[test]
fn scalar_probes_preserve_solver_counters_and_sticky_denial() {
    let mut objective = |point: ArrayView1<'_, f64>| -> Result<f64> { Ok(point[0]) };
    let mut calls = CountedObjective::new(&mut objective, Some(1));
    calls.counts.gradient = 3;
    calls.counts.hessian = 2;
    calls.counts.subproblems = 4;
    calls.counts.analytic_gradient = Some(0);
    calls.counts.analytic_hessian = Some(1);
    {
        let mut scalar = CountedScalar::new(&mut calls, 1);
        assert_eq!(
            scalar.evaluate(array![0.5].view()).expect("one row fits"),
            0.5
        );
        assert!(scalar.evaluate(array![0.25].view()).is_err());
        assert!(scalar.exhausted());
    }
    let counts = calls.refresh_counts();
    assert_eq!(counts.objective, 1);
    assert_eq!(counts.objective_batches, 1);
    assert_eq!(counts.gradient, 3);
    assert_eq!(counts.hessian, 2);
    assert_eq!(counts.subproblems, 4);
    assert_eq!(counts.analytic_gradient, Some(0));
    assert_eq!(counts.analytic_hessian, Some(1));
    assert_eq!(counts.analytic_constraint_jacobian, None);
}

/// A late constraint-batch denial retains invoked objective rows without a false physical merit charge.
#[test]
fn transformed_batch_preserves_target_channel_order_and_separate_count_scopes() {
    let shared = EvaluationLedger::new(EvaluationBudget { total: Some(3) });
    let model_ledger = shared.clone();
    let mut physical_order = Vec::new();
    {
        let mut merit = |points: ArrayView2<'_, f64>| -> Result<Option<ndarray::Array1<f64>>> {
            let Ok(mut objective) = model_ledger.reserve(points.nrows(), 0) else {
                return Ok(None);
            };
            for _ in points.rows() {
                objective.begin_objective(1)?;
                physical_order.push("objective");
            }
            drop(objective);
            let Ok(mut constraints) = model_ledger.reserve(0, points.nrows()) else {
                return Ok(None);
            };
            for _ in points.rows() {
                constraints.begin_constraints(1)?;
                physical_order.push("constraints");
            }
            Ok(Some(points.column(0).to_owned()))
        };
        let mut calls = CountedObjective::transformed(&mut merit, shared.clone(), Some(10), false);
        calls.counts.gradient = 2;
        calls.counts.hessian = 1;
        calls.counts.subproblems = 3;
        calls.counts.analytic_gradient = Some(0);
        assert_eq!(calls.remaining(), Some(10));
        assert!(
            calls
                .evaluate_batch(array![[0.25], [0.75]].view())
                .expect("budget denial is a stop")
                .is_none()
        );
        assert_eq!(calls.remaining(), Some(8));
        let inner = calls.refresh_counts();
        assert_eq!(inner.objective, 2);
        assert_eq!(inner.objective_batches, 1);
        assert_eq!(inner.constraints, 0);
        assert_eq!(inner.constraint_batches, 0);
        assert_eq!(inner.gradient, 2);
        assert_eq!(inner.hessian, 1);
        assert_eq!(inner.subproblems, 3);
        assert_eq!(inner.analytic_gradient, Some(0));
        let outer = shared.counts();
        assert_eq!(outer.objective, 2);
        assert_eq!(outer.objective_batches, 2);
        assert_eq!(outer.constraints, 0);
        assert_eq!(shared.remaining(), Some(1));
        assert!(shared.exhausted());
    }
    assert_eq!(physical_order, ["objective", "objective"]);
}

/// Inner own limits do not reserve physical rows or replace the shared ledger's independent denial signal.
#[test]
fn transformed_own_limit_is_independent_from_shared_physical_capacity() {
    let shared = EvaluationLedger::new(EvaluationBudget { total: Some(0) });
    let mut batch_sizes = Vec::new();
    {
        let mut merit = |points: ArrayView2<'_, f64>| -> Result<Option<ndarray::Array1<f64>>> {
            batch_sizes.push(points.nrows());
            Ok(Some(points.column(0).to_owned()))
        };
        let mut calls = CountedObjective::transformed(&mut merit, shared.clone(), Some(2), false);
        assert_eq!(calls.remaining(), Some(2));
        assert_eq!(
            calls
                .evaluate(array![0.25].view())
                .expect("one-row merit callback"),
            Some(0.25)
        );
        assert!(
            calls
                .evaluate_batch(array![[0.5], [0.75]].view())
                .expect("own limit denies whole batch")
                .is_none()
        );
        assert_eq!(calls.remaining(), Some(1));
        assert_eq!(
            calls
                .evaluate(array![0.5].view())
                .expect("remaining merit row fits"),
            Some(0.5)
        );
        {
            let mut scalar = CountedScalar::new(&mut calls, 1);
            assert!(scalar.evaluate(array![0.75].view()).is_err());
            assert!(scalar.exhausted());
        }
        assert_eq!(calls.refresh_counts().objective, 2);
        assert_eq!(calls.counts.objective_batches, 2);
        assert_eq!(shared.counts().total(), 0);
        assert!(!shared.exhausted());
    }
    assert_eq!(batch_sizes, [1, 1]);
}

/// Transformed callbacks reject physical reservation handoff and still report failed merit-boundary invocation work.
#[test]
fn transformed_reserved_calls_reject_and_callback_errors_keep_inner_counts() {
    let shared = EvaluationLedger::new(EvaluationBudget { total: Some(1) });
    let mut reservation = shared.reserve(1, 0).expect("hold a physical row");
    let mut invocations = 0;
    {
        let mut merit = |_points: ArrayView2<'_, f64>| -> Result<Option<ndarray::Array1<f64>>> {
            invocations += 1;
            Err(DesignOptError::Evaluation("original merit failure".into()))
        };
        let mut calls = CountedObjective::transformed(&mut merit, shared.clone(), None, false);
        assert_eq!(calls.remaining(), None);
        assert!(matches!(
            calls.evaluate_reserved(array![0.5].view(), &mut reservation),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert_eq!(calls.refresh_counts().objective, 0);
        drop(reservation);
        assert_eq!(shared.remaining(), Some(1));
        let error = calls
            .evaluate(array![0.5].view())
            .expect_err("preserve callback failure");
        assert_eq!(
            error,
            DesignOptError::Evaluation("original merit failure".into())
        );
        assert_eq!(calls.refresh_counts().objective, 1);
        assert_eq!(calls.counts.objective_batches, 1);
        assert_eq!(shared.counts().total(), 0);
        assert!(!shared.exhausted());
    }
    assert_eq!(invocations, 1);
}
