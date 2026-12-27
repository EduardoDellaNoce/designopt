//! Check COBYLA trust steps, geometry repairs, observation witnesses and radius evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::cobyla::{CobylaOptions, cobyla};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints, PenaltyFunction};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationBudget, EvaluationOptions, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-12,
        "{actual} differs from {expected}"
    );
}

fn check_row(actual: ArrayView1<'_, f64>, expected: &Value) {
    let values = expected.as_array().unwrap();
    assert_eq!(actual.len(), values.len());
    for (&x, y) in actual.iter().zip(values) {
        close(x, y);
    }
}

/// Compare the penalty change, recentering, accepted trials and simplex repair.
#[test]
fn trust_and_geometry_steps_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G115-cobyla.json")).unwrap();
    for case in data["cases"].as_array().unwrap() {
        let start = Array1::from_iter(
            case["initial"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap()),
        );
        let n = start.len();
        let bounds = PointBounds::new(Array1::zeros(n), Array1::from_elem(n, 10.0))?;
        let mut cost = |x: ArrayView1<'_, f64>| Ok(if n == 1 { -10.0 * x[0] } else { x[1] });
        let mut limit =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
        let mut source = NonlinearConstraints::with_optional_tolerances(&mut limit, None, None)?;
        let mut problem = PointProblem::new(&mut cost, bounds, start.view());
        problem.constraints = Some(&mut source);
        let options = CobylaOptions {
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            final_radius: case["final_radius"].as_f64().unwrap(),
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            retain_simplex: true,
            ..Default::default()
        };
        let result = cobyla(&mut problem, &options, None)?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["feasible"].as_bool(), result.feasible);
        check_row(result.point.view(), &case["point"]);
        close(result.objective_value.unwrap(), &case["objective_value"]);
        for (name, count) in result.counts.named_counts() {
            if let Some(expected) = case["counts"].get(name) {
                assert_eq!(expected, count.unwrap());
            }
        }
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.n_iterations, history.len());
        assert_eq!(result.history.len(), history.len());
        for (step, expected) in result.history.iter().zip(history) {
            assert_eq!(expected["iteration"], step.iteration);
            assert_eq!(expected["step_type"], step.step_type);
            assert_eq!(expected["accepted"], step.accepted);
            close(step.radius, &expected["radius"]);
            close(step.penalty, &expected["penalty"]);
            close(step.objective_value, &expected["objective_value"]);
            check_row(step.point.view(), &expected["point"]);
            check_row(
                step.constraints.as_ref().unwrap().inequality.view(),
                &expected["inequality"],
            );
            let simplex = step.simplex.as_ref().unwrap();
            assert_eq!(simplex.dim(), (n + 1, n));
            for (i, row) in simplex.rows().into_iter().enumerate() {
                check_row(row, &expected["simplex"][i]);
            }
        }
    }
    Ok(())
}

/// Powell's circle and ellipsoid (problems 2 and 3) have equal weighted squares at the minimum.
#[test]
fn powell_product_on_ellipsoid() -> Result<()> {
    for weights in [array![1.0, 1.0], array![1.0, 2.0, 3.0]] {
        let n = weights.len();
        let mut cost = |x: ArrayView1<'_, f64>| Ok(x.product());
        let mut ellipsoid = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![weights.dot(&x.mapv(|t| t * t)) - 1.0], array![])
        };
        let mut source =
            NonlinearConstraints::with_optional_tolerances(&mut ellipsoid, None, None)?;
        let mut problem = PointProblem::new(
            &mut cost,
            PointBounds::unbounded(n)?,
            Array1::ones(n).view(),
        );
        problem.constraints = Some(&mut source);
        let options = CobylaOptions {
            initial_radius: 0.5,
            ..Default::default()
        };
        let result = cobyla(&mut problem, &options, None)?;
        assert!(result.success, "{} at {:?}", result.message, result.point);
        let expected = weights.mapv(|weight| (n as f64 * weight).sqrt().recip());
        for (&x, &target) in result.point.iter().zip(&expected) {
            assert!((x.abs() - target).abs() < 1e-5);
        }
        assert!((result.objective_value.unwrap() + expected.product()).abs() < 1e-8);
        assert_eq!(result.history.last().unwrap().radius, options.final_radius);
        assert_eq!(result.counts.objective, result.counts.constraints);
    }
    Ok(())
}

/// An equality needs an uphill move on the free coordinates inside a partially unbounded box.
#[test]
fn equality_needs_an_increased_penalty() -> Result<()> {
    let bounds = PointBounds::new(array![0., 0., 2.], array![2., f64::INFINITY, 2.])?;
    let mut cost = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        Ok(-10.0 * x[0] - x[1])
    };
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] + x[1] - 0.6], array![x[0] - 0.25])
    };
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(&mut cost, bounds.clone(), array![1., 0., 2.].view());
    problem.constraints = Some(&mut source);
    let result = cobyla(&mut problem, &CobylaOptions::default(), None)?;
    assert!(result.success, "{} at {:?}", result.message, result.point);
    assert!(
        (&result.point - array![0.25, 0.35, 2.0])
            .iter()
            .all(|v| v.abs() < 1e-6)
    );
    let last = result.history.last().unwrap();
    assert!(last.penalty > 10.0 && last.simplex.is_none());
    assert_eq!(result.final_constraints, last.constraints);
    Ok(())
}

/// Stage two maximizes y at x = 0, the unique minimizer of max(1 + x, 1 - x).
#[test]
fn inconsistent_rows_leave_room_for_the_objective() -> Result<()> {
    let bounds = PointBounds::new(
        array![f64::NEG_INFINITY, f64::NEG_INFINITY],
        array![f64::INFINITY, 0.5],
    )?;
    let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[1]);
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1. + x[0], 1. - x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(&mut cost, bounds, array![0.25, 0.0].view());
    problem.constraints = Some(&mut source);
    let result = cobyla(&mut problem, &CobylaOptions::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!(!result.success && result.feasible == Some(false));
    assert!(result.point[0].abs() < 1e-7 && (result.point[1] - 0.5).abs() < 1e-7);
    assert!((result.constraint_violation.unwrap() - 1.0).abs() < 1e-7);
    Ok(())
}

/// A denied residual batch preserves the accepted observation and charges the trial objective.
#[test]
fn interrupted_trial_cannot_replace_the_constraint_witness() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut calls = 0;
    let mut rows = |x: ArrayView1<'_, f64>| {
        calls += 1;
        ConstraintResiduals::new(array![x[0] - 2.0 * calls as f64], array![])
    };
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-2.], array![3.])?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut source);
    let options = CobylaOptions {
        max_evaluations: 5,
        ..Default::default()
    };
    problem.evaluation_budget = EvaluationBudget { total: Some(0) };
    let denied = cobyla(&mut problem, &options, None)?;
    assert_eq!(denied.status, OptimizationStatus::MaxEvaluations);
    assert!(denied.feasible.is_none() && denied.objective_value.is_none());
    assert_eq!(denied.counts.total(), 0);
    problem.evaluation_budget = EvaluationBudget::default();
    let result = cobyla(
        &mut problem,
        &options,
        Some(&mut |_| panic!("incomplete step")),
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(
        (result.counts.objective, result.counts.constraints, calls),
        (3, 2, 2)
    );
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.point, array![1.]);
    assert_eq!(result.objective_value, Some(-1.));
    assert_eq!(result.final_constraints.unwrap().inequality, array![-3.]);
    Ok(())
}

/// Progress receives all records and can override the final radius test.
#[test]
fn progress_precedes_convergence_even_with_thinning() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![0.].view());
    let options = CobylaOptions {
        final_radius: 0.25,
        history_limit: Some(1),
        ..Default::default()
    };
    let mut calls = 0;
    let result = cobyla(
        &mut problem,
        &options,
        Some(&mut |record| {
            calls += 1;
            assert_eq!(record.iteration, calls);
            assert!(record.counts.objective > 0 && record.elapsed_seconds >= 0.0);
            record.radius == options.final_radius
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, calls);
    assert!(calls > 1 && result.history.len() == 1);
    problem.bounds = PointBounds::new(array![2.], array![2.])?;
    let fixed = cobyla(&mut problem, &CobylaOptions::default(), None)?;
    assert!(fixed.success);
    assert_eq!((fixed.counts.objective, fixed.counts.subproblems), (1, 0));
    Ok(())
}

/// An invalid radius, a rounded edge or an infinite merit cannot establish convergence.
#[test]
fn unavailable_models_cannot_support_convergence() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![1e16].view());
    let mut options = CobylaOptions {
        final_radius: 2.,
        ..Default::default()
    };
    assert!(matches!(
        cobyla(&mut problem, &options, None),
        Err(DesignOptError::InvalidInput(_))
    ));
    options.final_radius = 1e-6;
    problem.initial_design = array![[0.], [1.]];
    assert!(matches!(
        cobyla(&mut problem, &options, None),
        Err(DesignOptError::InvalidInput(_))
    ));
    problem.initial_design = array![[1e16]];
    let collapsed = cobyla(&mut problem, &options, None)?;
    assert_eq!(
        collapsed.status,
        OptimizationStatus::NoRepresentableProgress
    );
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    problem.constraints = Some(&mut source);
    problem.initial_design.fill(0.);
    options.evaluation = EvaluationOptions {
        penalty_constant: 1.,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let saturated = cobyla(&mut problem, &options, None)?;
    assert_eq!(saturated.status, OptimizationStatus::NumericalError);
    assert!(!saturated.success);
    Ok(())
}
