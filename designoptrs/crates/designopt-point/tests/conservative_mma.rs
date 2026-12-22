//! Protect conservative trial checks of the method of moving asymptotes (MMA).
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedOptions, ConstraintJacobians, ConstraintResiduals,
    ConstraintTolerances, MmaGlobalization, MmaSubproblemContext, MmaSubproblemSelection,
    MovingAsymptotesOptions, NonlinearConstraints, method_of_moving_asymptotes,
    method_of_moving_asymptotes_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

/// The Python trial sequence includes both a retry limit and a denied constraint row.
#[test]
fn conservative_mma_matches_reference() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G068-conservative-mma.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let options = MovingAsymptotesOptions {
            common: ConstrainedOptions {
                max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
                max_evaluations: case["evaluation_budget"]["total"]
                    .as_u64()
                    .map(|n| n as usize),
                ..Default::default()
            },
            globalization: MmaGlobalization::from_name(case["globalization"].as_str().unwrap())
                .unwrap(),
            max_inner_iterations: case["max_inner_iterations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let bounds = PointBounds::new(
            array![case["lower"].as_f64().unwrap()],
            array![case["upper"].as_f64().unwrap()],
        )?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![(x[0] - 0.5).powi(2) - 0.5], array![])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.0]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[2.0 * x[0] - 1.0]],
                equality: Array2::zeros((0, 1)),
            })
        };
        let mut solver = |model: &MmaSubproblemContext| {
            Ok(MmaSubproblemSelection {
                variables: array![(model.initial_point[0] + 1.0) / 2.0, 0.0],
                success: Some(true),
            })
        };
        let result = method_of_moving_asymptotes_with_callbacks(
            &mut objective,
            array![case["initial_design"].as_f64().unwrap()].view(),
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
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["point"][0], result.point[0]);
        assert_eq!(case["objective_value"], result.objective_value.unwrap());
        let expected = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), expected.len());
        for (record, expected) in result.history.iter().zip(expected) {
            let step = record.moving_asymptotes.as_ref().unwrap();
            assert_eq!(expected["objective_change"], step.objective_change);
            assert_eq!(expected["feasible"], step.feasible);
            assert_eq!(
                expected["monotonicity_verified"],
                step.monotonicity_verified.unwrap()
            );
            assert_eq!(expected["inner_iterations"], step.inner_iterations);
            let rho = step.rho.as_ref().unwrap();
            assert_eq!(rho.dim(), (step.inner_iterations + 1, 2));
            for ((i, j), value) in rho.indexed_iter() {
                assert!((value - expected["rho"][i][j].as_f64().unwrap()).abs() < 1e-14);
            }
        }
    }
    Ok(())
}

/// Centered evaluation must preserve an unchanged design even for a nonbinary constant.
#[test]
fn stationary_trial_keeps_the_center_value() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |_: ArrayView1<'_, f64>| Ok(0.1);
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = MovingAsymptotesOptions {
        globalization: MmaGlobalization::Conservative,
        ..Default::default()
    };
    let result = method_of_moving_asymptotes(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert_eq!(result.counts.subproblems, 1);
    assert!(result.stationarity_evidence.is_some());
    assert_eq!(
        result.history[0]
            .moving_asymptotes
            .as_ref()
            .unwrap()
            .monotonicity_verified,
        Some(false)
    );
    Ok(())
}

/// The artificial-variable model must enforce corrections on either sign of a curved equality.
#[test]
fn signed_equalities_gain_curvature_only_on_the_underestimate() -> Result<()> {
    for sign in [1.0, -1.0] {
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![], array![sign * (x[0] - 0.5).powi(2)])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(0, 1, 1e-6)?)?;
        let options = MovingAsymptotesOptions {
            common: ConstrainedOptions {
                max_iterations: 1,
                ..Default::default()
            },
            globalization: MmaGlobalization::Conservative,
            ..Default::default()
        };
        let mut predictions = Vec::new();
        let mut solver = |model: &MmaSubproblemContext| {
            let variables = array![0.75, 0.0, 0.0];
            predictions.push(model.constraints(variables.view())?);
            Ok(MmaSubproblemSelection {
                variables,
                success: Some(true),
            })
        };
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: Array2::zeros((0, 1)),
                equality: array![[0.0]],
            })
        };
        let result = method_of_moving_asymptotes_with_callbacks(
            &mut objective,
            array![0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                jacobian: Some(&mut jacobian),
                mma_solver: Some(&mut solver),
                ..Default::default()
            },
            None,
        )?;
        let step = result.history[0].moving_asymptotes.as_ref().unwrap();
        let rho = step.rho.as_ref().unwrap();
        let i = if sign > 0.0 { 1 } else { 2 };
        assert!((rho[(2, i)] - 0.515625).abs() < 1e-14);
        assert_eq!(predictions.len(), 3);
        assert!((predictions[2][i - 1] - 0.06875).abs() < 1e-14);
        assert_eq!(predictions[2][2 - i], 0.0);
        assert_eq!(rho[(2, 3 - i)], 0.0);
        assert!(!step.feasible);
        assert_eq!(step.monotonicity_verified, Some(false));
    }
    Ok(())
}

/// A fixed coordinate stays out of the model. The progress callback sees only accepted steps.
#[test]
fn objective_corrections_survive_history_thinning() -> Result<()> {
    let bounds = PointBounds::new(array![7.0, 0.0], array![7.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[1] - 0.3).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[1] - 0.9], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = MovingAsymptotesOptions {
        common: ConstrainedOptions {
            history_limit: Some(0),
            ..Default::default()
        },
        globalization: MmaGlobalization::Conservative,
        retain_derivatives: false,
        ..Default::default()
    };
    let mut solves = 0;
    let mut observed = 0;
    let result = method_of_moving_asymptotes(
        &mut objective,
        array![7.0, 0.8].view(),
        &bounds,
        &mut constraints,
        &options,
        Some(&mut |record| {
            let step = record.moving_asymptotes.as_ref().unwrap();
            let rho = step.rho.as_ref().unwrap();
            assert!(step.positive_coefficients.is_none());
            assert_eq!(record.point[0], 7.0);
            assert_eq!(rho.nrows(), step.inner_iterations + 1);
            assert!(step.feasible);
            if observed == 0 {
                assert!(rho[(step.inner_iterations, 0)] > rho[(0, 0)]);
            }
            observed += 1;
            solves += rho.nrows();
            false
        }),
    )?;
    assert!(result.history.is_empty());
    assert_eq!(observed, result.n_iterations);
    assert_eq!(solves, result.counts.subproblems);
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!((result.point[1] - 0.3).abs() < 1e-4);
    Ok(())
}

/// A conservative solve requires positive curvature and a final stationarity check.
#[test]
fn invalid_globalization_is_rejected() {
    assert!(MmaGlobalization::from_name("always").is_none());
    let mut options = MovingAsymptotesOptions {
        globalization: MmaGlobalization::Conservative,
        raa0: 0.0,
        ..Default::default()
    };
    assert!(options.validate().unwrap_err().to_string().contains("raa0"));
    options.raa0 = 0.1;
    options.stationarity = None;
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("stationarity")
    );
}
