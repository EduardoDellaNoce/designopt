//! Check LINCOA's feasible trust steps and off-face interpolation samples.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstraintResiduals, DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints,
};
use designopt_point::lincoa::{LincoaIteration, LincoaOptions, lincoa};
use designopt_point::programming::LinearConstraints;
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationBudget, EvaluationOptions, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

fn two_faces() -> LinearConstraints {
    let mut rows = LinearConstraints::empty(2);
    rows.inequality_matrix = array![[1., 0.], [1., 1.]];
    rows.inequality_rhs = array![0.1, 0.4];
    rows
}

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-10,
        "{actual} differs from {expected}"
    );
}

fn check_optional(actual: Option<f64>, expected: &Value) {
    if expected.is_null() {
        assert!(actual.is_none());
    } else {
        close(actual.unwrap(), expected);
    }
}

/// The first trust ray hits both planes. The solution leaves the first plane.
#[test]
fn active_set_and_geometry_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G119-lincoa.json")).unwrap();
    let mut rows = two_faces();
    let mut limits = NonlinearConstraints::from_linear(&mut rows, 0.0)?;
    let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2) + (x[1] - 0.7).powi(2));
    let bounds = PointBounds::new(array![-1., -1.], array![1., 1.])?;
    let mut problem = PointProblem::new(&mut cost, bounds, array![0., 0.].view());
    problem.constraints = Some(&mut limits);
    let options = LincoaOptions {
        max_iterations: data["options"]["max_iterations"].as_u64().unwrap() as usize,
        retain_model: data["options"]["retain_model"].as_bool().unwrap(),
        ..Default::default()
    };
    let result = lincoa(&mut problem, &options, None)?;
    assert_eq!(data["status"], result.status.as_str());
    assert_eq!(data["success"], result.success);
    assert_eq!(data["feasible"].as_bool(), result.feasible);
    assert_eq!(data["objective"], result.counts.objective);
    assert_eq!(data["constraints"], result.counts.constraints);
    assert_eq!(data["subproblems"], result.counts.subproblems);
    let history = data["history"].as_array().unwrap();
    assert_eq!(history.len(), result.history.len());
    for (record, expected) in result.history.iter().zip(history) {
        assert_eq!(expected["step_kind"], record.step_kind);
        assert_eq!(expected["active_set_changes"], record.active_set_changes);
        assert_eq!(
            expected["replaced_index"].as_u64().map(|n| n as usize),
            record.replaced_index
        );
        close(record.objective_value, &expected["objective_value"]);
        close(record.radius, &expected["radius"]);
        close(record.trust_radius, &expected["trust_radius"]);
        check_optional(
            record.trial_objective_value,
            &expected["trial_objective_value"],
        );
        check_optional(record.reduction_ratio, &expected["reduction_ratio"]);
        check_optional(record.denominator, &expected["denominator"]);
        let constraints = record.constraints.as_ref().unwrap();
        assert_eq!(constraints.violation(), 0.0);
        let hessian = record.model_hessian.as_ref().unwrap();
        for i in 0..2 {
            close(record.point[i], &expected["point"][i]);
            close(constraints.inequality[i], &expected["inequality"][i]);
            check_optional(
                record.trial_point.as_ref().map(|x| x[i]),
                &expected["trial_point"][i],
            );
            for j in 0..2 {
                close(hessian[[i, j]], &expected["model_hessian"][i][j]);
            }
        }
    }
    assert_eq!(
        result.final_constraints,
        result.history.last().unwrap().constraints
    );
    Ok(())
}

/// Trust trials stay feasible on the Hock-Schittkowski equalities and active inequalities.
#[test]
fn published_minima() -> Result<()> {
    for number in [9, 24, 28, 37] {
        let case = hock_schittkowski(number)?;
        let mut rows = case.problem.linear_constraints.clone();
        let mut source =
            NonlinearConstraints::from_linear(&mut rows, DEFAULT_CONSTRAINT_TOLERANCE)?;
        let mut objective = |x: ArrayView1<'_, f64>| {
            assert!(case.problem.bounds.contains(x));
            case.problem.objective(x)
        };
        let mut problem = PointProblem::new(
            &mut objective,
            case.problem.bounds.clone(),
            case.problem.initial_design.view(),
        );
        problem.constraints = Some(&mut source);
        let options = LincoaOptions::default();
        let result = lincoa(&mut problem, &options, None)?;
        assert!(
            result.success,
            "HS{number}: {} at {:?}",
            result.message, result.point
        );
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|v| v.abs() < 1e-6),
            "HS{number}: {:?}",
            result.point
        );
        assert!(
            (result.objective_value.unwrap() - case.value).abs()
                < 1e-10 * case.value.abs().max(1.0)
        );
        assert_eq!(result.counts.constraints, 0);
        assert_eq!((result.counts.gradient, result.counts.hessian), (0, 0));
        let last = result.history.last().unwrap();
        assert_eq!(last.radius, options.final_radius);
        assert!(last.model_hessian.is_none());
        assert_eq!(result.final_constraints, last.constraints);
        for record in result.history {
            if record.step_kind != "geometry"
                && let Some(trial) = record.trial_point
            {
                assert!(
                    case.problem.evaluate_constraints(trial.view())?.violation()
                        <= DEFAULT_CONSTRAINT_TOLERANCE
                );
            }
        }
    }
    Ok(())
}

/// A denied row never promotes a better infeasible initialization sample.
#[test]
fn budget_preserves_feasible_center() -> Result<()> {
    for budget in [0, 3, 5, 8] {
        let mut rows = two_faces();
        let mut source = NonlinearConstraints::from_linear(&mut rows, 0.0)?;
        let mut calls = 0;
        let mut cost = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok((x[0] - 0.3).powi(2) + (x[1] - 0.7).powi(2))
        };
        let mut problem =
            PointProblem::new(&mut cost, PointBounds::unbounded(2)?, array![0., 0.].view());
        problem.constraints = Some(&mut source);
        problem.evaluation_budget = EvaluationBudget {
            total: Some(budget),
        };
        let options = LincoaOptions {
            max_evaluations: 5,
            ..Default::default()
        };
        let result = lincoa(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.counts.objective, budget.min(5));
        assert_eq!(result.counts.objective_batches, calls);
        assert_eq!(result.counts.constraints, 0);
        assert_eq!(result.point, array![0., 0.]);
        assert_eq!(result.feasible, (budget > 0).then_some(true));
        assert_eq!(result.final_constraints.is_some(), budget > 0);
        if budget == 0 {
            assert!(result.objective_value.is_none());
        } else {
            assert!((result.objective_value.unwrap() - 0.58).abs() < 1e-12);
            assert_eq!(
                result.final_constraints.unwrap().inequality,
                array![-0.1, -0.4]
            );
        }
    }
    Ok(())
}

/// The model uses configured constraint penalties even when affine rows cost no callbacks.
#[test]
fn linear_residuals_contribute_to_the_merit() -> Result<()> {
    let mut rows = LinearConstraints::empty(1);
    rows.inequality_matrix = array![[1.]];
    rows.inequality_rhs = array![0.];
    let mut limits = NonlinearConstraints::from_linear(&mut rows, 0.0)?;
    let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![0.].view());
    problem.constraints = Some(&mut limits);
    let options = LincoaOptions {
        max_iterations: 1,
        retain_model: true,
        evaluation: EvaluationOptions {
            penalty_constant: 0.5,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = lincoa(&mut problem, &options, None)?;
    let record = &result.history[0];
    for (row, &value) in record
        .interpolation_points
        .as_ref()
        .unwrap()
        .rows()
        .into_iter()
        .zip(record.interpolation_values.as_ref().unwrap())
    {
        assert_eq!(value, -row[0] + 2. * row[0].max(0.).powi(2));
    }
    assert_eq!(result.counts.constraints, 0);
    Ok(())
}

/// A narrow interval needs one-sided samples while a fixed coordinate stays out of the model.
#[test]
fn narrow_box_and_progress() -> Result<()> {
    let bounds = PointBounds::new(array![0., 2.], array![0.25, 2.])?;
    let mut cost = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        Ok((x[0] - 0.03).powi(2))
    };
    let mut problem = PointProblem::new(&mut cost, bounds.clone(), array![0., 2.].view());
    let options = LincoaOptions {
        retain_history: false,
        retain_model: true,
        n_interpolation_points: Some(3),
        ..Default::default()
    };
    let mut seen = 0;
    let mut stop = |record: &LincoaIteration| {
        seen += 1;
        assert_eq!(record.interpolation_points.as_ref().unwrap().dim(), (3, 1));
        assert_eq!(record.point[1], 2.0);
        record.step_kind == "converged"
    };
    let result = lincoa(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success && result.history.is_empty());
    assert_eq!(result.n_iterations, seen);
    assert!((result.point[0] - 0.03).abs() < 1e-7);
    Ok(())
}

/// Only a genuinely fixed box can converge without separate interpolation points.
#[test]
fn fixed_and_rounded_are_distinct() -> Result<()> {
    for upper in [1e30, f64::INFINITY] {
        let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0]);
        let bounds = PointBounds::new(array![1e30], array![upper])?;
        let mut problem = PointProblem::new(&mut cost, bounds, array![1e30].view());
        let result = lincoa(&mut problem, &Default::default(), None)?;
        assert_eq!(result.counts.objective, 1);
        assert_eq!(result.success, upper.is_finite());
        if !result.success {
            assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
        }
    }
    Ok(())
}

/// Invalid controls, an infeasible start and opaque residuals fail before a callback.
#[test]
fn invalid_options_and_domain() -> Result<()> {
    let mut cost = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected callback") };
    let mut rows = two_faces();
    let mut limits = NonlinearConstraints::from_linear(&mut rows, 0.0)?;
    let mut nonlinear =
        |_: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> { panic!("unexpected callback") };
    let mut callback = NonlinearConstraints::with_optional_tolerances(&mut nonlinear, None, None)?;
    let mut problem =
        PointProblem::new(&mut cost, PointBounds::unbounded(2)?, array![0., 0.].view());
    for options in [
        LincoaOptions {
            n_interpolation_points: Some(3),
            ..Default::default()
        },
        LincoaOptions {
            final_radius: 2.,
            ..Default::default()
        },
        LincoaOptions {
            max_evaluations: 0,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            lincoa(&mut problem, &options, None),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    problem.constraints = Some(&mut callback);
    assert!(matches!(
        lincoa(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    problem.initial_design = array![[1., 0.]];
    problem.constraints = Some(&mut limits);
    assert!(matches!(
        lincoa(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}
