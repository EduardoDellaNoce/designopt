//! Check trust-region symmetric rank-one (SR1) and Powell-damped
//! Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::trust_region::{TrustRegionHessian, TrustRegionOptions, trust_region};
use designopt_point::{HessianVectorDifference, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

/// Rejected trials change the model, exact secants skip SR1, and BFGS damps negative curvature.
#[test]
fn quadratic_updates_match_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G065-trust-region-updates.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let curvature = case["curvature"].as_f64().unwrap();
        let result = trust_region(
            &mut |x: ArrayView1<'_, f64>| Ok(curvature * x[0].powi(2) / 2.0),
            array![1.0].view(),
            &PointBounds::new(array![-5.0], array![5.0])?,
            &TrustRegionOptions {
                hessian: TrustRegionHessian::from_name(case["hessian"].as_str().unwrap()).unwrap(),
                initial_radius: case["initial_radius"].as_f64().unwrap(),
                ..Default::default()
            },
            Some(&mut |x: ArrayView1<'_, f64>| Ok(array![curvature * x[0]])),
            None,
            None,
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert!((result.point[0] - case["point"][0].as_f64().unwrap()).abs() <= 1e-12);
        let counts = &case["counts"];
        assert_eq!(counts["objective"], result.counts.objective);
        assert_eq!(counts["gradient"], result.counts.gradient);
        assert_eq!(counts["hessian"], result.counts.hessian);
        assert_eq!(counts["subproblems"], result.counts.subproblems);
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (trial, expected) in result.history.iter().zip(history) {
            for (actual, value) in [
                (
                    trial.hessian.as_ref().unwrap()[[0, 0]],
                    &expected["hessian"][0][0],
                ),
                (trial.point[0], &expected["point"][0]),
                (trial.trial_point[0], &expected["trial_point"][0]),
                (
                    trial.gradient.as_ref().unwrap()[0],
                    &expected["gradient"][0],
                ),
                (trial.trust_radius, &expected["trust_radius"]),
            ] {
                assert!((actual - value.as_f64().unwrap()).abs() <= 1e-12);
            }
            assert_eq!(
                expected["hessian_inertia"],
                serde_json::json!(trial.hessian_inertia)
            );
            assert_eq!(
                expected["hessian_update_skipped"],
                trial.hessian_update_skipped.unwrap()
            );
            assert_eq!(expected["step_accepted"], trial.step_accepted);
        }
    }
    Ok(())
}

/// Two independent secants recover both diagonal curvatures of a quadratic.
#[test]
fn independent_steps_recover_the_hessian() -> Result<()> {
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) + 2.0 * x[1].powi(2)),
        array![1.0, 1.0].view(),
        &PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?,
        &TrustRegionOptions {
            hessian: TrustRegionHessian::Sr1,
            initial_radius: 0.25,
            cg_tolerance: 1e-8,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0], 4.0 * x[1]])),
        None,
        None,
        None,
    )?;
    let model = result.history[2].hessian.as_ref().unwrap();
    assert!(
        (model - array![[2.0, 0.0], [0.0, 4.0]])
            .iter()
            .all(|v| v.abs() <= 1e-12)
    );
    assert!(result.success);
    Ok(())
}

/// Orthogonal and nearly orthogonal residuals must leave the model unchanged.
#[test]
fn guarded_update_is_visible_before_callback_stop() -> Result<()> {
    for delta in [0.0, 1e-10] {
        let result = trust_region(
            &mut |x: ArrayView1<'_, f64>| {
                Ok((1.0 + delta) * x[0].powi(2) / 2.0 + x[0] * (x[1] - 1.0))
            },
            array![0.0, 0.0].view(),
            &PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?,
            &TrustRegionOptions {
                hessian: TrustRegionHessian::Sr1,
                retain_history: false,
                ..Default::default()
            },
            Some(&mut |x: ArrayView1<'_, f64>| Ok(array![(1.0 + delta) * x[0] + x[1] - 1.0, x[0]])),
            None,
            None,
            Some(&mut |trial| {
                assert_eq!(trial.hessian_update_skipped, Some(true));
                true
            }),
        )?;
        assert_eq!(result.status, OptimizationStatus::Stopped);
        assert_eq!(result.projected_gradient_norm, Some(1.0));
    }
    Ok(())
}

/// A denied gradient keeps the accepted design without a callback or false stationarity.
#[test]
fn denied_gradient_preserves_acceptance() -> Result<()> {
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.0].view(),
        &PointBounds::new(array![-2.0], array![2.0])?,
        &TrustRegionOptions {
            hessian: TrustRegionHessian::Sr1,
            max_evaluations: Some(4),
            retain_derivatives: false,
            ..Default::default()
        },
        None,
        None,
        None,
        Some(&mut |_| panic!("The budget interrupted the update")),
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.projected_gradient_norm, None);
    assert_eq!(result.counts.objective, 4);
    assert_eq!(result.counts.gradient, 1);
    assert_eq!(result.history[0].hessian_update_skipped, Some(true));
    assert_eq!(result.history[0].hessian_inertia, None);
    Ok(())
}

/// A quasi-Newton model cannot use a second source of Hessian information.
#[test]
fn updates_reject_matrix_free_products() {
    let options = TrustRegionOptions {
        hessian: TrustRegionHessian::Bfgs,
        hessian_vector_difference: Some(HessianVectorDifference::Central),
        ..Default::default()
    };
    assert!(
        matches!(options.validate(), Err(DesignOptError::InvalidInput(message)) if message.contains("hessian_vector_difference"))
    );
}
