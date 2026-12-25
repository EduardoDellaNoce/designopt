//! Check dense ball solves and the scope of the Moré–Sorensen certificate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::trust_region::{
    TrustRegionHessian, TrustRegionOptions, TrustRegionSubproblem, trust_region,
};
use designopt_point::{HessianVectorDifference, OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

/// Interior, boundary and singular steps must match the Python certificates and work counts.
#[test]
fn more_sorensen_trials_match_reference_vectors() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G080-trust-region-more-sorensen.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let mut options = TrustRegionOptions {
            subproblem: TrustRegionSubproblem::from_name(case["subproblem"].as_str().unwrap())
                .unwrap(),
            max_iterations: 1,
            ..Default::default()
        };
        if case["error"] == "ValueError" {
            options.hessian_vector_difference = HessianVectorDifference::from_name(
                case["hessian_vector_difference"].as_str().unwrap(),
            );
            assert!(
                matches!(options.validate(), Err(DesignOptError::InvalidInput(message))
                if message.contains("hessian_vector_difference"))
            );
            continue;
        }
        options.initial_radius = case["initial_radius"].as_f64().unwrap();
        let limit = case["limit"].as_f64().unwrap();
        let pair = |name: &str| {
            array![
                case[name][0].as_f64().unwrap(),
                case[name][1].as_f64().unwrap()
            ]
        };
        let matrix = Array2::from_diag(&pair("diagonal"));
        let linear = pair("linear");
        let result = trust_region(
            &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&matrix.dot(&x)) / 2.0 + x.dot(&linear)),
            array![0., 0.].view(),
            &PointBounds::new(array![-limit, -5.], array![limit, 5.])?,
            &options,
            Some(&mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + &linear)),
            Some(&mut |_: ArrayView1<'_, f64>| Ok(matrix.clone())),
            None,
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str(), "{case}");
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["hessian"], result.counts.hessian);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        assert_eq!(result.history.len(), result.n_iterations);
        let Some(trial) = result.history.first() else {
            continue;
        };
        for (&actual, expected) in trial.trial_point.iter().zip(pair("trial_point")) {
            assert!((actual - expected).abs() <= 1e-14);
        }
        assert!(
            (trial.predicted_reduction - case["predicted_reduction"].as_f64().unwrap()).abs()
                <= 1e-14
        );
        assert!((trial.lambda_.unwrap() - case["lambda_"].as_f64().unwrap()).abs() <= 1e-14);
        assert_eq!(case["hard_case"].as_bool(), trial.hard_case);
        assert_eq!(case["ball_optimal"].as_bool(), trial.ball_optimal);
        assert_eq!(case["secular_iterations"], trial.secular_iterations);
        assert_eq!(case["cg_iterations"], trial.cg_iterations);
        assert_eq!(case["cg_stop_reason"], trial.cg_stop_reason.as_str());
        assert_eq!(case["used_cauchy_step"], trial.used_cauchy_step);
        assert_eq!(case["subproblem_fallback"], trial.subproblem_fallback);
    }
    Ok(())
}

/// Two nearby eigenvalues must not hide a solution at the singular shift.
#[test]
fn hard_case_keeps_a_small_positive_eigenvalue_gap() -> Result<()> {
    let scale = 2.0_f64.powi(53);
    let matrix = array![[-scale, 0.], [0., -scale + 1.]];
    let linear = array![0., 0.5];
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&matrix.dot(&x)) / 2.0 + x.dot(&linear)),
        array![0., 0.].view(),
        &PointBounds::unbounded(2)?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::MoreSorensen,
            max_iterations: 1,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + &linear)),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(matrix.clone())),
        None,
        None,
    )?;
    let trial = &result.history[0];
    assert_eq!(trial.hard_case, Some(true));
    assert_eq!(trial.ball_optimal, Some(true));
    // At shift 2^53 the second equation is p[1] = -1/2.
    assert!((trial.trial_point[1] + 0.5).abs() < 1e-14);
    assert!((trial.trial_point[0].abs() - 0.75_f64.sqrt()).abs() < 1e-14);
    Ok(())
}

/// A repeated lowest eigenvalue allows any null-space direction in the hard case.
#[test]
fn hard_case_completes_the_step_in_a_repeated_eigenspace() -> Result<()> {
    let matrix = array![[1., 2., 0.], [2., 1., 0.], [0., 0., -1.]];
    let linear = array![1., 1., 0.];
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&matrix.dot(&x)) / 2.0 + x.dot(&linear)),
        array![0., 0., 0.].view(),
        &PointBounds::unbounded(3)?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::MoreSorensen,
            max_iterations: 1,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + &linear)),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(matrix.clone())),
        None,
        None,
    )?;
    let trial = &result.history[0];
    let step = &trial.trial_point;
    // At shift 1 the two nonzero rows of the shifted matrix are both [2, 2, 0].
    assert!((step[0] + step[1] + 0.5).abs() < 1e-14);
    assert!((step.dot(step) - 1.0).abs() < 1e-14);
    assert!((trial.lambda_.unwrap() - 1.0).abs() < 1e-14);
    assert_eq!(trial.hard_case, Some(true));
    assert_eq!(trial.ball_optimal, Some(true));
    Ok(())
}

/// Finite differences on a coupled model reach the published Rosenbrock minimum.
#[test]
fn more_sorensen_reaches_rosenbrock_minimum() -> Result<()> {
    let case = more_garbow_hillstrom(1)?;
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| case.problem.objective(x),
        case.problem.initial_design.view(),
        &PointBounds::unbounded(2)?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::MoreSorensen,
            gradient_tolerance: 1e-9,
            ..Default::default()
        },
        None,
        None,
        None,
        None,
    )?;
    assert!(result.success, "{:?}", result.status);
    assert!((&result.point - case.design).iter().all(|v| v.abs() < 1e-6));
    assert!((result.objective_value.unwrap() - case.value).abs() < 1e-12);
    Ok(())
}

/// A denied trial still counts the solve on the initial symmetric rank-one model.
#[test]
fn denied_trial_counts_the_ball_solve() -> Result<()> {
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.].view(),
        &PointBounds::new(array![-5.], array![5.])?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::MoreSorensen,
            hessian: TrustRegionHessian::Sr1,
            max_evaluations: Some(1),
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(&x * 2.0)),
        None,
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && result.history.is_empty());
    assert_eq!(result.counts.objective, 1);
    assert_eq!(result.counts.hessian, 0);
    assert_eq!(result.counts.subproblems, 1);
    Ok(())
}

/// A matrix-free callback must fail before the first objective evaluation.
#[test]
fn more_sorensen_requires_a_dense_model() -> Result<()> {
    let result = trust_region(
        &mut |_: ArrayView1<'_, f64>| panic!("unexpected objective call"),
        array![1.].view(),
        &PointBounds::new(array![-5.], array![5.])?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::MoreSorensen,
            ..Default::default()
        },
        None,
        None,
        Some(&mut |_, v| Ok(&v * 2.0)),
        None,
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(message))
        if message.contains("hessian_vector_function")));
    Ok(())
}

/// Snapping a held coordinate to its bound invalidates the free ball certificate in the callback.
#[test]
fn held_motion_invalidates_the_certificate() -> Result<()> {
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0] + x[1] - (x[0] - 1.).powi(2)),
        array![1. + f64::EPSILON, 0.].view(),
        &PointBounds::new(array![1., -5.], array![5., 5.])?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::MoreSorensen,
            retain_history: false,
            retain_derivatives: false,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![1. - 2. * (x[0] - 1.), 1.])),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![[-2., 0.], [0., 0.]])),
        None,
        Some(&mut |trial| {
            assert_eq!(trial.trial_point, array![1., -1.]);
            assert_eq!(trial.lambda_, Some(1.));
            assert_eq!(trial.ball_optimal, Some(false));
            assert!(trial.hessian.is_none());
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty());
    Ok(())
}
