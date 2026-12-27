//! Check the dogleg path on the free subspace and both Cauchy safeguards.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::trust_region::{TrustRegionOptions, TrustRegionSubproblem, trust_region};
use designopt_point::{HessianVectorDifference, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

/// Match the Python trial, work counts and reason for a Cauchy step on diagonal models.
#[test]
fn dogleg_trials_match_reference_vectors() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G067-trust-region-dogleg.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    for case in vectors["cases"].as_array().unwrap() {
        let subproblem = TrustRegionSubproblem::from_name(case["subproblem"].as_str().unwrap());
        if case["error"] == "ValueError" {
            if let Some(method) = subproblem {
                let options = TrustRegionOptions {
                    subproblem: method,
                    hessian_vector_difference: HessianVectorDifference::from_name(
                        case["hessian_vector_difference"].as_str().unwrap(),
                    ),
                    ..Default::default()
                };
                assert!(matches!(
                    options.validate(),
                    Err(DesignOptError::InvalidInput(_))
                ));
            } else {
                assert_eq!(case["subproblem"], "unknown");
            }
            continue;
        }
        let options = TrustRegionOptions {
            subproblem: subproblem.unwrap(),
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            minimum_radius: case["minimum_radius"].as_f64().unwrap(),
            max_iterations: 1,
            ..Default::default()
        };
        let a = case["diagonal"][0].as_f64().unwrap();
        let b = case["diagonal"][1].as_f64().unwrap();
        let result = trust_region(
            &mut |x: ArrayView1<'_, f64>| {
                Ok((a * x[0] * x[0] + b * x[1] * x[1]) / 2.0 - 2.0 * x.sum())
            },
            array![0.0, 0.0].view(),
            &bounds,
            &options,
            Some(&mut |x: ArrayView1<'_, f64>| Ok(array![a * x[0] - 2.0, b * x[1] - 2.0])),
            Some(&mut |_: ArrayView1<'_, f64>| Ok(array![[a, 0.0], [0.0, b]])),
            None,
            None,
        )?;
        let trial = &result.history[0];
        let tolerance = 1e-14 * options.initial_radius.min(1.0);
        for i in 0..2 {
            assert!((result.point[i] - case["point"][i].as_f64().unwrap()).abs() < tolerance);
        }
        let fraction = result.point[0].hypot(result.point[1]) / options.initial_radius;
        assert!(fraction <= 1.0 + 1e-14);
        let expected_norm = case["point"][0]
            .as_f64()
            .unwrap()
            .hypot(case["point"][1].as_f64().unwrap());
        assert!((fraction - expected_norm / options.initial_radius).abs() < 1e-14);
        assert!(
            (trial.predicted_reduction - case["predicted_reduction"].as_f64().unwrap()).abs()
                < tolerance
        );
        assert_eq!(
            trial.next_trust_radius,
            case["next_trust_radius"].as_f64().unwrap()
        );
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["cg_iterations"], trial.cg_iterations);
        assert_eq!(case["cg_stop_reason"], trial.cg_stop_reason.as_str());
        assert_eq!(case["subproblem_fallback"], trial.subproblem_fallback);
        assert_eq!(case["used_cauchy_step"], trial.used_cauchy_step);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["hessian"], result.counts.hessian);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
    }
    Ok(())
}

/// The held negative curvature must not cause a fallback when a bound blocks Newton.
#[test]
fn dogleg_box_safeguard_uses_only_free_curvature() -> Result<()> {
    let matrix = array![[-1., 0., 0.], [0., 2., 3.], [0., 3., 5.]];
    let linear = array![1., 1., 2.];
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&matrix.dot(&x)) / 2.0 + x.dot(&linear)),
        array![0., 0., 0.].view(),
        &PointBounds::new(array![0., -5., -5.], array![5., 0., 5.])?,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Dogleg,
            initial_radius: 3.0,
            max_iterations: 1,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + &linear)),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(matrix.clone())),
        None,
        None,
    )?;
    let trial = &result.history[0];
    assert!(trial.used_cauchy_step && !trial.subproblem_fallback);
    assert_eq!(trial.trial_point[0], 0.0);
    assert!((trial.trial_point[1] + 5.0 / 34.0).abs() < 1e-14);
    assert!((trial.trial_point[2] + 10.0 / 34.0).abs() < 1e-14);
    Ok(())
}
