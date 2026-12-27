//! Check generalized Lanczos trust-region (GLTR) steps and their evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::trust_region::{
    GltrStopReason, TrustRegionOptions, TrustRegionSubproblem, trust_region,
};
use designopt_point::{HessianVectorDifference, OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

/// Breakdown and residual convergence must remain independent on the same subspace.
#[test]
fn gltr_trials_match_reference_vectors() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G081-trust-region-gltr.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let mut options = TrustRegionOptions {
            subproblem: TrustRegionSubproblem::from_name(case["subproblem"].as_str().unwrap())
                .unwrap(),
            gltr_tolerance: case["gltr_tolerance"].as_f64().unwrap(),
            max_iterations: 1,
            ..Default::default()
        };
        if case["error"] == "ValueError" {
            assert!(
                matches!(options.validate(), Err(DesignOptError::InvalidInput(message))
                if message.contains("gltr_tolerance"))
            );
            continue;
        }
        options.initial_radius = case["initial_radius"].as_f64().unwrap();
        let pair = |name: &str| {
            array![
                case[name][0].as_f64().unwrap(),
                case[name][1].as_f64().unwrap()
            ]
        };
        let matrix = Array2::from_shape_fn((2, 2), |(i, j)| case["B"][i][j].as_f64().unwrap());
        let linear = pair("g");
        let mut products = 0;
        let result = trust_region(
            &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&matrix.dot(&x)) / 2.0 + x.dot(&linear)),
            array![0., 0.].view(),
            &PointBounds::new(pair("lower"), array![2., 2.])?,
            &options,
            Some(&mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + &linear)),
            None,
            Some(&mut |_, v| {
                products += 1;
                Ok(matrix.dot(&v))
            }),
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str(), "{case}");
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        let counts = &case["counts"];
        assert_eq!(counts["gradient"], result.counts.gradient);
        assert_eq!(counts["objective"], result.counts.objective);
        assert_eq!(counts["hessian"], result.counts.hessian);
        assert_eq!(
            counts["hessian_vector_products"],
            result.counts.hessian_vector_products
        );
        assert_eq!(products, result.counts.hessian_vector_products);
        assert_eq!(counts["subproblems"], result.counts.subproblems);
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
        assert_eq!(case["gltr_iterations"], trial.gltr_iterations);
        assert_eq!(case["gltr_stop_reason"], trial.gltr_stop_reason.as_str());
        assert_eq!(
            case["subspace_converged"].as_bool(),
            trial.subspace_converged
        );
        assert_eq!(case["cg_iterations"], trial.cg_iterations);
        assert_eq!(case["cg_stop_reason"], trial.cg_stop_reason.as_str());
        assert_eq!(case["secular_iterations"], trial.secular_iterations);
        assert_eq!(case["used_cauchy_step"], trial.used_cauchy_step);
        for field in ["ball_optimal", "lambda_", "hard_case"] {
            assert_eq!(case[field]["state"], "unavailable");
        }
        assert!(
            trial.ball_optimal.is_none() && trial.lambda_.is_none() && trial.hard_case.is_none()
        );
    }
    Ok(())
}

/// Dense finite-difference models must reach the published Rosenbrock minimum.
#[test]
fn gltr_reaches_rosenbrock_minimum() -> Result<()> {
    let case = more_garbow_hillstrom(1)?;
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| case.problem.objective(x),
        case.problem.initial_design.view(),
        &PointBounds::unbounded(2)?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Gltr,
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

/// Gradient probes must respect the active face and count only work before the callback.
#[test]
fn lanczos_products_stay_on_the_free_face() -> Result<()> {
    let diagonal = array![1., -2., 0.];
    let linear = array![1., -0.8, 1.8];
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&(&diagonal * &x)) / 2.0 + x.dot(&linear)),
        array![0., 0., 0.].view(),
        &PointBounds::new(array![0., -2., -2.], array![2., 2., 2.])?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Gltr,
            hessian_vector_difference: Some(HessianVectorDifference::Central),
            retain_history: false,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| {
            assert_eq!(x[0], 0.);
            Ok(&linear + &diagonal * &x)
        }),
        None,
        None,
        Some(&mut |trial| {
            assert_eq!(trial.gltr_stop_reason, GltrStopReason::DimensionLimit);
            assert_eq!(trial.gltr_iterations, 2);
            assert_eq!(trial.subspace_converged, Some(true));
            assert!(
                (&trial.trial_point - array![0., 0.8, -0.6])
                    .iter()
                    .all(|v| v.abs() < 1e-7)
            );
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty());
    assert_eq!(result.counts.hessian, 0);
    assert_eq!(result.counts.hessian_vector_products, 2);
    assert_eq!(result.counts.gradient, 5);
    Ok(())
}

/// A denied trial preserves the completed product and the attempted solve.
#[test]
fn budget_after_lanczos() -> Result<()> {
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.].view(),
        &PointBounds::unbounded(1)?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Gltr,
            max_evaluations: Some(1),
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(&x * 2.0)),
        None,
        Some(&mut |_, v| Ok(&v * 2.0)),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && result.history.is_empty());
    assert_eq!(result.counts.hessian_vector_products, 1);
    assert_eq!(result.counts.subproblems, 1);
    Ok(())
}

/// Rounding a subnormal gradient norm must not enlarge the trust ball.
#[test]
fn tiny_gradient_preserves_the_radius() -> Result<()> {
    let tiny = f64::from_bits(1);
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(tiny * x.sum()),
        array![0., 0.].view(),
        &PointBounds::unbounded(2)?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Gltr,
            max_iterations: 1,
            gradient_tolerance: 0.0,
            ..Default::default()
        },
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![tiny, tiny])),
        None,
        Some(&mut |_, _| Ok(array![0., 0.])),
        None,
    )?;
    assert!(
        result.history[0]
            .trial_point
            .iter()
            .all(|&x| (x + std::f64::consts::FRAC_1_SQRT_2).abs() <= f64::EPSILON)
    );
    Ok(())
}
