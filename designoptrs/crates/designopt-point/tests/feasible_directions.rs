//! Check feasible direction LPs, accepted steps and final stationarity evidence.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedOptions, ConstraintJacobians, ConstraintResiduals,
    DifferenceScheme, NonlinearConstraints,
};
use designopt_point::feasible_directions::{
    FeasibleDirectionsOptions, FeasibleDirectionsVariant, feasible_directions,
    feasible_directions_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn vector(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

/// Pivot rounding and cancellation affect the last places of direction and step entries.
fn check_vector(actual: &Array1<f64>, expected: &Value) {
    let expected = vector(expected);
    assert_eq!(actual.len(), expected.len());
    assert!(
        (actual - &expected).iter().all(|x| x.abs() <= 1e-14),
        "{actual:?} differs from {expected:?}"
    );
}

/// Match both direction programs, an evaluation denial and invalid requests.
#[test]
fn feasible_directions_matches_designoptpy() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G085-feasible-directions.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let slack = case["slack"].as_f64().unwrap();
        let bounds = PointBounds::new(vector(&case["lower"]), vector(&case["upper"]))?;
        let options = FeasibleDirectionsOptions {
            common: ConstrainedOptions {
                max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
                max_evaluations: case["max_evaluations"].as_u64().map(|cap| cap as usize),
                ..Default::default()
            },
            variant: FeasibleDirectionsVariant::from_name(case["variant"].as_str().unwrap())
                .unwrap(),
            push_off_factors: case["push_off_factors"].as_f64().map(Into::into),
            ..Default::default()
        };
        let mut rows = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![x[0] + x[1] - slack], array![])
        };
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1., 0., 0.]);
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[1., 1., 0.]],
                equality: Array2::zeros((0, 3)),
            })
        };
        let result = feasible_directions_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
            vector(&case["initial_design"]).view(),
            &bounds,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
            None,
        );
        if let Some(expected) = case["error"].as_str() {
            assert!(
                matches!(result,Err(DesignOptError::InvalidInput(message)) if message==expected)
            );
            continue;
        }
        let result = result?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["constraints"], result.counts.constraints);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        check_vector(&result.point, &case["point"]);
        assert!(
            (result.objective_value.unwrap() - case["objective_value"].as_f64().unwrap()).abs()
                <= 1e-14
        );
        let history = case["history"].as_array().unwrap();
        assert_eq!(history.len(), result.history.len());
        for (record, expected) in result.history.iter().zip(history) {
            let step = record.feasible_directions.as_ref().unwrap();
            let lp = record.program_result.as_ref().unwrap();
            check_vector(&record.point, &expected["point"]);
            check_vector(&step.direction, &expected["direction"]);
            assert_eq!(step.epsilon, expected["epsilon"].as_f64());
            assert_eq!(
                expected["line_search_iterations"],
                step.line_search_iterations
            );
            assert_eq!(expected["step_size"], step.step_size);
            assert_eq!(expected["linear_program"]["status"], lp.status.as_str());
            assert!(
                (lp.objective_value.unwrap()
                    - expected["linear_program"]["objective_value"]
                        .as_f64()
                        .unwrap())
                .abs()
                    <= 1e-14
            );
        }
    }
    Ok(())
}

/// The default method reaches the published intersection of two HS24 inequalities.
#[test]
fn topkis_veinott_reaches_the_hs24_corner() -> Result<()> {
    let case = hock_schittkowski(24)?;
    let problem = &case.problem;
    let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = feasible_directions(
        &mut |x: ArrayView1<'_, f64>| problem.objective(x),
        problem.initial_design.view(),
        &problem.bounds,
        &mut constraints,
        &FeasibleDirectionsOptions::default(),
        None,
    )?;
    assert!(result.success, "{:?} at {:?}", result.status, result.point);
    assert!(result.stationarity_evidence.unwrap().stationary);
    assert!(
        (&result.point - &case.design)
            .iter()
            .all(|x| x.abs() < 1e-7)
    );
    assert!((result.objective_value.unwrap() - case.value).abs() < 1e-7);
    assert!(
        result
            .history
            .iter()
            .all(|step| step.constraints.violation() == 0.)
    );
    Ok(())
}

/// A nearby inactive upper bound cannot certify stationarity at positive epsilon.
#[test]
fn zoutendijk_shrinks_epsilon_to_take_the_last_step() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let options = FeasibleDirectionsOptions {
        variant: FeasibleDirectionsVariant::Zoutendijk,
        ..Default::default()
    };
    let result = feasible_directions(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.995].view(),
        &PointBounds::new(array![f64::NEG_INFINITY], array![1.])?,
        &mut constraints,
        &options,
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![1.]);
    assert!(result.counts.subproblems > result.n_iterations);
    let last = result.history.last().unwrap();
    assert_eq!(last.feasible_directions.as_ref().unwrap().epsilon, Some(0.));
    assert_eq!(
        last.program_result.as_ref().unwrap().objective_value,
        Some(0.)
    );
    Ok(())
}

/// A flat redundant row blocks strict descent but still permits objective descent.
#[test]
fn zero_margin_still_requires_stationarity_unless_progress_stops() -> Result<()> {
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-x[0].powi(2)], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut options = FeasibleDirectionsOptions::default();
    let result = feasible_directions(
        &mut objective,
        array![0.].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert!(!result.success);
    assert!((result.stationarity.unwrap() - 1.).abs() < 1e-12);
    options.common.history_limit = Some(0);
    options.retain_derivative_records = true;
    options.retain_evaluations = false;
    let stopped = feasible_directions(
        &mut objective,
        array![0.].view(),
        &bounds,
        &mut constraints,
        &options,
        Some(&mut |record| {
            assert!(record.gradient_record.is_some());
            assert!(record.constraint_jacobian_record.is_some());
            assert!(
                record
                    .feasible_directions
                    .as_ref()
                    .unwrap()
                    .evaluation
                    .is_none()
            );
            true
        }),
    )?;
    assert_eq!(stopped.status, OptimizationStatus::Stopped);
    assert!(stopped.history.is_empty() && stopped.stationarity_evidence.is_none());
    Ok(())
}

/// A denied Jacobian cannot erase the completed gradient or leave a convergence claim.
#[test]
fn final_jacobian_denial_preserves_the_gradient_count() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-x[0]], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let options = FeasibleDirectionsOptions {
        common: ConstrainedOptions {
            difference_scheme: DifferenceScheme::OneSided,
            max_evaluations: Some(6),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = feasible_directions(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.objective + result.counts.constraints, 6);
    assert_eq!(result.counts.gradient, 2);
    assert!(!result.success && result.stationarity_evidence.is_none());
    Ok(())
}

/// A pivot limit cannot establish a zero margin, even at a feasible start.
#[test]
fn incomplete_direction_program_never_proves_convergence() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut options = FeasibleDirectionsOptions::default();
    options.simplex_options.max_iterations = 0;
    let result = feasible_directions(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.0].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.counts.subproblems, 1);
    assert!(!result.success && result.stationarity_evidence.is_none());
    Ok(())
}

/// The feasibility check must reject even a satisfied equality before evaluating the objective.
#[test]
fn equality_rows_are_rejected_at_the_start() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0]]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = feasible_directions(
        &mut |_: ArrayView1<'_, f64>| panic!("unexpected objective call"),
        array![0.0].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &FeasibleDirectionsOptions::default(),
        None,
    );
    assert!(
        matches!(result, Err(DesignOptError::InvalidInput(message)) if message.contains("equalities"))
    );
    Ok(())
}
