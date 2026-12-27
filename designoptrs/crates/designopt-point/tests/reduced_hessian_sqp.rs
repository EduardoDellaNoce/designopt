//! Reduced curvature, active bounds and elastic recovery in sequential quadratic programming.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptions,
    ConstraintJacobians, ConstraintResiduals, NonlinearConstraints,
};
use designopt_point::reduced_hessian_sqp::{
    ReducedHessianSqpDiagnostics, ReducedHessianSqpOptions, reduced_hessian_sqp,
    reduced_hessian_sqp_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn diagnostics(record: &ConstrainedIteration) -> &ReducedHessianSqpDiagnostics {
    let Some(ConstrainedDiagnostics::ReducedHessianSqp(step)) = record.diagnostics.as_deref()
    else {
        panic!("Missing reduced-Hessian QP details.")
    };
    step
}
fn vector(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}
fn close(x: &Array1<f64>, target: &Value) {
    assert!(
        (x - vector(target)).iter().all(|v| v.abs() <= 1e-12),
        "{x:?} versus {target}"
    );
}

/// Match the Python working sets when a bound blocks one step and releases on the next.
#[test]
fn bound_release_and_interrupted_trial_match_designoptpy() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G123-reduced-hessian-sqp.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let mut rows =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 2. * x[1]]);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![x[0], 4. * (x[1] - 5.)]);
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: Array2::zeros((0, 2)),
                equality: array![[1., -2.]],
            })
        };
        let result = reduced_hessian_sqp_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) / 2. + 2. * (x[1] - 5.).powi(2)),
            vector(&case["initial_design"]).view(),
            &PointBounds::new(vector(&case["lower"]), vector(&case["upper"]))?,
            &mut constraints,
            &ReducedHessianSqpOptions {
                common: ConstrainedOptions {
                    max_evaluations: case["max_evaluations"].as_u64().map(|v| v as usize),
                    ..Default::default()
                },
                ..Default::default()
            },
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["constraints"], result.counts.constraints);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        assert_eq!(case["counts"]["hessian"], result.counts.hessian);
        close(&result.point, &case["point"]);
        assert!(
            (result.objective_value.unwrap() - case["objective_value"].as_f64().unwrap()).abs()
                <= 1e-12
        );
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (record, expected) in result.history.iter().zip(history) {
            let step = diagnostics(record);
            close(&record.point, &expected["point"]);
            assert!(
                (record.objective_value - expected["objective_value"].as_f64().unwrap()).abs()
                    <= 1e-12
            );
            assert_eq!(expected["basic"], serde_json::json!(step.basic));
            assert_eq!(expected["superbasic"], serde_json::json!(step.superbasic));
            assert_eq!(expected["nonbasic"], serde_json::json!(step.nonbasic));
            assert_eq!(expected["qp_iterations"], step.qp_iterations);
            assert_eq!(expected["step_length"], step.step_length);
            close(&step.penalties, &expected["penalties"]);
            close(&step.multipliers, &expected["multipliers"]);
            assert!(
                (step.optimality_residual.unwrap()
                    - expected["optimality_residual"].as_f64().unwrap())
                .abs()
                    <= 1e-12
            );
        }
    }
    Ok(())
}

/// A stationary elastic model must retry before abandoning a recoverable start.
#[test]
fn elastic_stationarity_increases_the_violation_cost() -> Result<()> {
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![1. - x[0] * x[0]]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2e4 * x[0]]);
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: Array2::zeros((0, 1)),
            equality: array![[-2. * x[0]]],
        })
    };
    let result = reduced_hessian_sqp_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(1e4 * x[0] * x[0]),
        array![0.1].view(),
        &PointBounds::new(array![0.], array![1.5])?,
        &mut constraints,
        &ReducedHessianSqpOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success && (result.point[0] - 1.).abs() < 1e-6);
    let first = diagnostics(&result.history[0]);
    assert_eq!(first.elastic_weights, array![1e4, 1e5]);
    assert!((first.elastic_variables[0] - 0.71).abs() < 1e-12);
    assert_eq!(result.counts.subproblems, result.n_iterations + 2);
    Ok(())
}

/// The shortest descent penalty vector satisfies rho[0] + 4 rho[1] = 7.5.
#[test]
fn merit_penalties_have_minimum_norm() -> Result<()> {
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 1., x[1] - 2.]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: Array2::zeros((0, 2)),
            equality: Array2::eye(2),
        })
    };
    let result = reduced_hessian_sqp_with_callbacks(
        &mut |_: ArrayView1<'_, f64>| Ok(0.),
        array![0., 0.].view(),
        &PointBounds::unbounded(2)?,
        &mut constraints,
        &ReducedHessianSqpOptions::default(),
        &mut ConstrainedCallbacks {
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success);
    let first = diagnostics(&result.history[0]);
    assert!((first.penalties[0] - 7.5 / 17.).abs() < 1e-12);
    assert!((first.penalties[1] - 30. / 17.).abs() < 1e-12);
    Ok(())
}

/// Benchmark minima need both the original residual tests and independent evidence.
#[test]
fn hock_schittkowski_reference_minima() -> Result<()> {
    for number in [14, 22, 26, 28, 71, 72, 76, 100, 106] {
        let case = hock_schittkowski(number)?;
        let p = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| p.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let result = reduced_hessian_sqp(
            &mut |x: ArrayView1<'_, f64>| p.objective(x),
            p.initial_design.view(),
            &p.bounds,
            &mut constraints,
            &ReducedHessianSqpOptions::default(),
            None,
        )?;
        assert!(
            result.success,
            "HS{number}: {:?}, {:?}, {} steps",
            result.status, result.point, result.n_iterations
        );
        assert!(result.stationarity_evidence.unwrap().stationary);
        assert!(
            (result.objective_value.unwrap() - case.value).abs() < 1e-6,
            "HS{number}: {:?}",
            result.objective_value
        );
        let tol = if number == 26 { 1e-3 } else { 1e-5 };
        assert!(
            result
                .point
                .iter()
                .zip(&case.design)
                .all(|(x, y)| (x - y).abs() <= tol + 1e-7 * y.abs()),
            "HS{number}: {:?}",
            result.point
        );
    }
    Ok(())
}

/// A loose native tolerance cannot bypass verification. A callback can stop with history off.
#[test]
fn independent_verification_and_callback_priority() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let mut options = ReducedHessianSqpOptions {
        tolerance: 1.1,
        ..Default::default()
    };
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let result = reduced_hessian_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Stalled);
    options.common.history_limit = Some(0);
    let result = reduced_hessian_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &bounds,
        &mut constraints,
        &options,
        Some(&mut |_| true),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty() && result.stationarity_evidence.is_none());
    options.memory = 0;
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("memory")
    );
    Ok(())
}
