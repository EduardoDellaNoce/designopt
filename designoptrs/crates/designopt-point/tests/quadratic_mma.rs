//! Check conservative convex separable quadratic approximations.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedOptions, ConstraintJacobians, ConstraintResiduals,
    ConstraintTolerances, MmaApproximation, MmaGlobalization, MmaSubproblemContext,
    MmaSubproblemSelection, MovingAsymptotesOptions, NonlinearConstraints,
    method_of_moving_asymptotes, method_of_moving_asymptotes_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn vector(values: &Value) -> Array1<f64> {
    Array1::from_iter(
        values
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() <= 1e-12,
        "{actual} differs from {expected}"
    );
}

/// Two active constraints must share a dual solve. A failed solve preserves the incumbent.
#[test]
fn quadratic_mma_matches_reference() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G087-quadratic-mma.json"
    ))
    .unwrap();
    assert_eq!(
        MovingAsymptotesOptions::default().approximation,
        MmaApproximation::Mma
    );
    assert!(MmaApproximation::from_name("linear").is_none());
    for case in reference["cases"].as_array().unwrap() {
        let settings = &case["options"];
        let approximation =
            MmaApproximation::from_name(settings["approximation"].as_str().unwrap()).unwrap();
        if let Some(message) = case["error"].as_str() {
            let invalid = MovingAsymptotesOptions {
                approximation,
                ..Default::default()
            };
            assert!(
                matches!(invalid.validate(), Err(DesignOptError::InvalidInput(text)) if text == message)
            );
            continue;
        }
        let options = MovingAsymptotesOptions {
            common: ConstrainedOptions {
                max_iterations: settings["max_iterations"].as_u64().unwrap() as usize,
                ..Default::default()
            },
            globalization: MmaGlobalization::from_name(settings["globalization"].as_str().unwrap())
                .unwrap(),
            approximation,
            raa0: settings["raa0"].as_f64().unwrap(),
            subproblem_max_iterations: settings["subproblem_max_iterations"].as_u64().unwrap()
                as usize,
            ..Default::default()
        };
        let bounds = PointBounds::new(vector(&case["lower"]), vector(&case["upper"]))?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-3.8 * x[0] - 3.2 * x[1]);
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![x[0] - 0.265, x[0] + x[1] - 0.565], array![])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(2, 0, 1e-6)?)?;
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-3.8, -3.2]);
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[1., 0.], [1., 1.]],
                equality: Array2::zeros((0, 2)),
            })
        };
        let result = method_of_moving_asymptotes_with_callbacks(
            &mut objective,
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
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        for i in 0..2 {
            close(result.point[i], &case["point"][i]);
        }
        close(result.objective_value.unwrap(), &case["objective_value"]);
        let expected = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), expected.len());
        for (record, expected) in result.history.iter().zip(expected) {
            let step = record.moving_asymptotes.as_ref().unwrap();
            assert_eq!(expected["feasible"], step.feasible);
            assert_eq!(
                expected["monotonicity_verified"],
                step.monotonicity_verified.unwrap()
            );
            assert_eq!(expected["inner_iterations"], step.inner_iterations);
            assert_eq!(step.constant, vector(&expected["constant"]));
            assert!(step.positive_coefficients.is_none() && step.negative_coefficients.is_none());
            let rho = step.rho.as_ref().unwrap();
            assert_eq!(rho.dim(), (1, 3));
            assert_eq!(rho.row(0), vector(&expected["rho"][0]));
            let sub = record.approximation_result.as_ref().unwrap();
            let expected = &expected["subproblem"];
            assert_eq!(expected["success"], sub.success.unwrap());
            assert_eq!(expected["iterations"], sub.iterations.unwrap());
            assert_eq!(expected["barrier_parameter"]["state"], "unavailable");
            assert!(sub.barrier_parameter.is_none());
            close(sub.residual_norm.unwrap(), &expected["residual_norm"]);
            close(sub.objective_value, &expected["objective_value"]);
            for i in 0..2 {
                close(
                    sub.multipliers.as_ref().unwrap()[i],
                    &expected["multipliers"][i],
                );
                close(
                    sub.artificial_variables[i],
                    &expected["artificial_variables"][i],
                );
            }
        }
    }
    Ok(())
}

/// Clipping and changes to the active set must preserve the final stationarity check.
#[test]
fn quadratic_steps_reach_reference_minima() -> Result<()> {
    let options = MovingAsymptotesOptions {
        globalization: MmaGlobalization::Conservative,
        approximation: MmaApproximation::Quadratic,
        objective_tolerance: 1e-12,
        // At the HS37 minimum (-3456), the absolute tolerance spans only two
        // representable increments. Scale the change test while keeping the KKT checks.
        objective_relative_tolerance: 1e-13,
        ..Default::default()
    };
    for number in [18, 30, 37] {
        let case = hock_schittkowski(number)?;
        let p = &case.problem;
        let mut objective = |x: ArrayView1<'_, f64>| p.objective(x);
        let mut residuals = |x: ArrayView1<'_, f64>| p.evaluate_constraints(x);
        let start = p.evaluate_constraints(p.initial_design.view())?;
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(start.inequality.len(), start.equality.len(), 1e-6)?,
        )?;
        let result = method_of_moving_asymptotes(
            &mut objective,
            p.initial_design.view(),
            &p.bounds,
            &mut constraints,
            &options,
            None,
        )?;
        assert_eq!(
            result.status,
            OptimizationStatus::Converged,
            "HS{number}: {:?}, {:?}",
            result.point,
            result.mma_subproblem_failure
        );
        assert!(result.stationarity_evidence.is_some());
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|v| v.abs() < 1e-5)
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-7);
        for step in &result.history {
            let sub = step.approximation_result.as_ref().unwrap();
            assert!(sub.residual_norm.unwrap() <= options.subproblem_tolerance);
        }
    }
    Ok(())
}

/// A low artificial cost permits relaxation but cannot establish physical feasibility.
#[test]
fn quadratic_relaxation_preserves_the_measured_violation() -> Result<()> {
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = MovingAsymptotesOptions {
        common: ConstrainedOptions {
            max_iterations: 1,
            ..Default::default()
        },
        globalization: MmaGlobalization::Conservative,
        approximation: MmaApproximation::Quadratic,
        artificial_linear_cost: 0.3,
        ..Default::default()
    };
    let result = method_of_moving_asymptotes(
        &mut objective,
        array![0.2].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.point, array![1.]);
    let step = result.history[0].moving_asymptotes.as_ref().unwrap();
    assert!(!step.feasible);
    assert_eq!(step.monotonicity_verified, Some(false));
    // At the bound, y = 0.5 + 0.01 * 0.8^2 / 2 and lambda = c + d * y.
    let sub = result.history[0].approximation_result.as_ref().unwrap();
    assert!((sub.artificial_variables[0] - 0.5032).abs() < 1e-7);
    assert!((sub.multipliers.as_ref().unwrap()[0] - 0.8032).abs() < 1e-7);
    Ok(())
}

/// A custom solver sees the updated quadratic rows without fixed coordinates or new derivatives.
#[test]
fn quadratic_callbacks_see_the_corrected_model_until_acceptance_or_budget_stop() -> Result<()> {
    for budget in [None, Some(5)] {
        let options = MovingAsymptotesOptions {
            common: ConstrainedOptions {
                max_iterations: 1,
                max_evaluations: budget,
                ..Default::default()
            },
            globalization: MmaGlobalization::Conservative,
            approximation: MmaApproximation::Quadratic,
            ..Default::default()
        };
        let bounds = PointBounds::new(array![7., 0.], array![7., 2.])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[1]);
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![(x[1] - 1.).powi(2) - 1.], array![])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0., -1.]);
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[0., 0.]],
                equality: Array2::zeros((0, 2)),
            })
        };
        // A step of 0.5 with sigma=2 increases each prediction by rho/32.
        let mut parameters = [0.01, 0.1, 1.0, 8.8].into_iter();
        let mut solver = |model: &MmaSubproblemContext| {
            let variables = array![1.5, 0.];
            assert_eq!(model.initial_point, array![1., 0.]);
            assert_eq!(model.objective(variables.view())?, -1.5 + 0.01 / 32.);
            let predicted = model.constraints(variables.view())?[0];
            assert!((predicted - (-1. + parameters.next().unwrap() / 32.)).abs() < 1e-14);
            Ok(MmaSubproblemSelection {
                variables,
                success: Some(true),
            })
        };
        let result = method_of_moving_asymptotes_with_callbacks(
            &mut objective,
            array![7., 1.].view(),
            &bounds,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                mma_solver: Some(&mut solver),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.counts.gradient, 1);
        if budget.is_some() {
            assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
            assert!(result.history.is_empty());
            assert_eq!(result.counts.subproblems, 2);
            assert_eq!(result.point, array![7., 1.]);
        } else {
            let step = result.history[0].moving_asymptotes.as_ref().unwrap();
            assert_eq!(step.inner_iterations, 3);
            assert_eq!(step.monotonicity_verified, Some(true));
            assert_eq!(result.counts.subproblems, 4);
            assert_eq!(result.point, array![7., 1.5]);
        }
    }
    Ok(())
}
