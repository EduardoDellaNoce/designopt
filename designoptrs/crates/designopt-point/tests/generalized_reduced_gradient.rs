//! Check generalized reduced gradient (GRG) restoration and convergence evidence.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptions,
    ConstraintJacobians, ConstraintResiduals, DifferenceScheme, NonlinearConstraints,
};
use designopt_point::generalized_reduced_gradient::{
    GeneralizedReducedGradientDiagnostics, GeneralizedReducedGradientOptions,
    generalized_reduced_gradient, generalized_reduced_gradient_with_callbacks,
};
use designopt_point::programming::LinearConstraints;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn step(record: &ConstrainedIteration) -> &GeneralizedReducedGradientDiagnostics {
    let Some(ConstrainedDiagnostics::GeneralizedReducedGradient(step)) =
        record.diagnostics.as_deref()
    else {
        panic!("missing GRG diagnostics")
    };
    step
}

fn vector(data: &Value) -> Array1<f64> {
    Array1::from_iter(data.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
}

/// Match the Python first step, initial restoration, failed restoration and budget denial.
#[test]
fn restored_steps_match_designoptpy() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G124-generalized-reduced-gradient.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let options = GeneralizedReducedGradientOptions {
            common: ConstrainedOptions {
                max_evaluations: case["max_evaluations"].as_u64().map(|n| n as usize),
                ..Default::default()
            },
            max_restorations: case["max_restorations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let mut rows = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![], array![2. * x[1] - x[0] * x[0] - x[0]])
        };
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.5, 1.]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: Array2::zeros((0, 2)),
                equality: array![[-2. * x[0] - 1., 2.]],
            })
        };
        let result = generalized_reduced_gradient_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok(x[1] - 1.5 * x[0] + 0.5),
            vector(&case["initial_design"]).view(),
            &PointBounds::new(array![-3., -3.], array![3., 3.])?,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["feasible"].as_bool(), result.feasible);
        assert_eq!(case["objective_value"].as_f64(), result.objective_value);
        assert_eq!(vector(&case["point"]), result.point);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["constraints"], result.counts.constraints);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        let history = case["history"].as_array().unwrap();
        assert_eq!(history.len(), result.history.len());
        for (record, expected) in result.history.iter().zip(history) {
            let data = step(record);
            assert_eq!(record.point, vector(&expected["point"]));
            assert_eq!(
                serde_json::to_value(&data.basic).unwrap(),
                expected["basic"]
            );
            assert_eq!(
                serde_json::to_value(&data.superbasic).unwrap(),
                expected["superbasic"]
            );
            assert_eq!(
                data.reduced_gradient_norm,
                expected["reduced_gradient_norm"].as_f64()
            );
            assert_eq!(expected["newton_iterations"], data.newton_iterations);
            assert_eq!(expected["basis_changes"], data.basis_changes);
            assert_eq!(expected["step_length"], data.step_length);
            assert!(data.evaluation.is_some() && record.constraint_violation == 0.);
        }
    }
    Ok(())
}

/// Restore curved equalities and inequalities, including heat balances in different units.
#[test]
fn reference_minima_have_feasible_histories() -> Result<()> {
    let options = GeneralizedReducedGradientOptions::default();
    for number in [6, 12, 14, 15, 28, 71, 106] {
        let case = hock_schittkowski(number)?;
        let problem = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let result = generalized_reduced_gradient(
            &mut |x: ArrayView1<'_, f64>| problem.objective(x),
            problem.initial_design.view(),
            &problem.bounds,
            &mut constraints,
            &options,
            None,
        )?;
        assert!(
            result.success,
            "HS{number} {:?} after {} at {:?}, norm {:?}",
            result.status,
            result.n_iterations,
            result.point,
            result
                .history
                .last()
                .and_then(|r| step(r).reduced_gradient_norm)
        );
        assert!(result.stationarity_evidence.as_ref().unwrap().stationary);
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-6);
        for record in &result.history {
            let data = step(record);
            let residuals = problem.evaluate_constraints(record.point.view())?;
            assert_eq!(residuals, record.constraints);
            assert!(record.constraint_violation <= options.newton_tolerance);
            assert_eq!(data.slacks.len(), residuals.inequality.len());
            assert!(
                data.slacks
                    .iter()
                    .zip(&residuals.inequality)
                    .all(|(&s, g)| s >= 0. && (g + s).abs() <= options.newton_tolerance)
            );
        }
    }
    Ok(())
}

/// The large blocked x column must allow the independent motion y = -z.
#[test]
fn a_large_column_at_a_bound_can_leave_the_basis() -> Result<()> {
    let mut rows = LinearConstraints::new(
        Array2::zeros((0, 3)),
        array![],
        array![[1e8, 1., 1.]],
        array![0.],
    )?;
    let result = generalized_reduced_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(-2. * x[1] - x[2]),
        array![0., 0., 0.].view(),
        &PointBounds::new(array![0., -1., -1.], array![1., 1., 1.])?,
        &mut NonlinearConstraints::from_linear(&mut rows, 1e-6)?,
        &Default::default(),
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![0., 1., -1.]);
    Ok(())
}

/// A positive initial slack at design resolution must not block descent along y.
#[test]
fn initial_roundoff_slack_leaves_room_for_tangential_descent() -> Result<()> {
    for limit in [1_f64, 32.] {
        let mut rows = LinearConstraints::new(
            array![[1., 0.]],
            array![limit],
            Array2::zeros((0, 2)),
            array![],
        )?;
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1., -1.]);
        let result = generalized_reduced_gradient_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok(-x[0] - x[1]),
            array![limit.next_down(), 100.].view(),
            &PointBounds::new(array![0., 0.], array![limit + 1., 102.])?,
            &mut NonlinearConstraints::from_linear(&mut rows, 1e-6)?,
            &Default::default(),
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                ..Default::default()
            },
            None,
        )?;
        assert!(result.success);
        assert_eq!(result.objective_value, Some(-limit - 102.));
    }
    Ok(())
}

/// A fixed variable cannot affect the scaling of the slack direction.
#[test]
fn a_fixed_column_cannot_magnify_the_slack_step() -> Result<()> {
    let mut rows = LinearConstraints::new(
        array![[1e8, 1.]],
        array![0.],
        Array2::zeros((0, 2)),
        array![],
    )?;
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![0., 2. * (x[1] + 1.)]);
    let result = generalized_reduced_gradient_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok((x[1] + 1.).powi(2)),
        array![0., 0.].view(),
        &PointBounds::new(array![0., f64::NEG_INFINITY], array![0., f64::INFINITY])?,
        &mut NonlinearConstraints::from_linear(&mut rows, 1e-6)?,
        &Default::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![0., -1.]);
    Ok(())
}

/// A singular equality at a feasible start gives no reduced gradient evidence.
#[test]
fn rank_loss_cannot_certify_stationarity() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] * x[0]]);
    let result = generalized_reduced_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?,
        &Default::default(),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.feasible, Some(true));
    assert!(!result.success && result.stationarity_evidence.is_none());
    Ok(())
}

/// An unbounded Newton tolerance cannot bypass restoration.
#[test]
fn nonfinite_newton_tolerance_is_rejected() {
    let options = GeneralizedReducedGradientOptions {
        newton_tolerance: f64::INFINITY,
        ..Default::default()
    };
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("newton_tolerance")
    );
}

/// A loose native tolerance cannot turn a failed or incomplete check into convergence.
#[test]
fn stationarity_needs_independent_evidence() -> Result<()> {
    for (cap, status) in [
        (None, OptimizationStatus::Stalled),
        (Some(3), OptimizationStatus::MaxEvaluations),
    ] {
        let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
        let options = GeneralizedReducedGradientOptions {
            common: ConstrainedOptions {
                max_evaluations: cap,
                difference_scheme: DifferenceScheme::OneSided,
                ..Default::default()
            },
            tolerance: 1.1,
            ..Default::default()
        };
        let result = generalized_reduced_gradient(
            &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
            array![0.].view(),
            &PointBounds::new(array![-1.], array![1.])?,
            &mut NonlinearConstraints::bound_only(&mut rows),
            &options,
            None,
        )?;
        assert_eq!(result.status, status);
        assert!(!result.success);
        assert_eq!(result.stationarity_evidence.is_some(), cap.is_none());
    }
    Ok(())
}

/// A callback sees the stationarity candidate before verification, even without history.
#[test]
fn progress_precedes_convergence_without_history() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let options = GeneralizedReducedGradientOptions {
        common: ConstrainedOptions {
            history_limit: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = generalized_reduced_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &PointBounds::new(array![0.], array![1.])?,
        &mut NonlinearConstraints::bound_only(&mut rows),
        &options,
        Some(&mut |record| {
            assert_eq!(step(record).reduced_gradient_norm, Some(0.));
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty() && result.stationarity_evidence.is_none());
    Ok(())
}
