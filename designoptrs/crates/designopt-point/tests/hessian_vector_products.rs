//! Check matrix-free Hessian products, solver evidence and probe budgets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::trust_region::{TrustRegionOptions, trust_region};
use designopt_point::{
    HessianVectorDifference, Objective, ObjectiveGradient, OptimizationStatus, PointBounds,
    hessian_vector_product,
};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

fn vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Verify feasible stencils, products, work counts and stopping evidence against DesignOptPy.
#[test]
fn products_and_trials_match_reference_vectors() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G058-hessian-vector-products.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let bounds = PointBounds::new(vector(&case["lower"]), vector(&case["upper"]))?;
        let point = vector(&case["point"]);
        if case.get("vector").is_some() {
            let mut calls = 0;
            let mut gradient = |x: ArrayView1<'_, f64>| {
                calls += 1;
                assert!(bounds.contains(x));
                Ok(x.to_owned())
            };
            let result = hessian_vector_product(
                point.view(),
                vector(&case["vector"]).view(),
                None,
                Some(&mut gradient),
                Some(point.view()),
                Some(&bounds),
                HessianVectorDifference::from_name(case["difference"].as_str().unwrap()).unwrap(),
            );
            assert_eq!(case["gradient"], calls);
            if let Some(expected) = case.get("error") {
                assert!(
                    matches!(result, Err(DesignOptError::Numerical(message)) if message == expected.as_str().unwrap())
                );
            } else {
                let expected = vector(&case["product"]);
                assert!((&result? - &expected).iter().all(|d| d.abs() <= 1e-7));
            }
            continue;
        }
        let difference = case["hessian_vector_difference"]
            .as_str()
            .map(|name| HessianVectorDifference::from_name(name).unwrap());
        let options = TrustRegionOptions {
            hessian_vector_difference: difference,
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            cg_tolerance: case["cg_tolerance"].as_f64().unwrap(),
            ..Default::default()
        };
        let mut product = |_x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
            assert_eq!(v[0], 0.0);
            Ok(array![0.0, v[1], 4.0 * v[2]])
        };
        let result = trust_region(
            &mut |x: ArrayView1<'_, f64>| Ok(x[0] + x[1].powi(2) / 2.0 + 2.0 * x[2].powi(2)),
            vector(&case["initial_design"]).view(),
            &bounds,
            &options,
            Some(&mut |x: ArrayView1<'_, f64>| {
                assert_eq!(x[0], 0.0);
                Ok(array![1.0, x[1], 4.0 * x[2]])
            }),
            None,
            if difference.is_none() {
                Some(&mut product)
            } else {
                None
            },
            None,
        )?;
        let trial = &result.history[0];
        let tolerance = if difference.is_none() { 1e-12 } else { 1e-7 };
        assert!(
            (&result.point - &point)
                .iter()
                .all(|d| d.abs() <= tolerance)
        );
        assert!(
            (trial.predicted_reduction - case["predicted_reduction"].as_f64().unwrap()).abs()
                <= tolerance
        );
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["objective"], result.counts.objective);
        assert_eq!(case["gradient"], result.counts.gradient);
        assert_eq!(
            case["hessian_vector_products"],
            result.counts.hessian_vector_products
        );
        assert_eq!(case["cg_iterations"], trial.cg_iterations);
        assert_eq!(case["cg_stop_reason"], trial.cg_stop_reason.as_str());
        assert_eq!(result.counts.hessian, 0);
        assert!(trial.hessian.is_none());
    }
    Ok(())
}

/// A denied second probe counts the attempted gradients but no completed product.
#[test]
fn denied_gradient_probe_stops_at_the_accepted_design() -> Result<()> {
    let mut gradient =
        ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            scalar.evaluate(x)?;
            Ok(array![2.0 * x[0]])
        });
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.0].view(),
        &PointBounds::new(array![-2.0], array![2.0])?,
        &TrustRegionOptions {
            max_evaluations: Some(3),
            hessian_vector_difference: Some(HessianVectorDifference::Central),
            ..Default::default()
        },
        Some(&mut gradient),
        None,
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.point, array![1.0]);
    assert_eq!(result.counts.objective, 3);
    assert_eq!(result.counts.gradient, 3);
    assert_eq!(result.counts.analytic_gradient, Some(3));
    assert_eq!(result.counts.hessian_vector_products, 0);
    Ok(())
}

/// The model must use the actual displacement when a held coordinate moves onto a bound.
#[test]
fn snapped_step_uses_its_own_product() -> Result<()> {
    let origin = 2.0_f64.powi(52);
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(((x[0] - origin).powi(2) + x[1].powi(2)) / 2.0),
        array![origin + 1.0, 1.0].view(),
        &PointBounds::new(array![origin, -2.0], array![f64::INFINITY, 2.0])?,
        &TrustRegionOptions::default(),
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0] - origin, x[1]])),
        None,
        Some(&mut |_, v| Ok(v.to_owned())),
        None,
    )?;
    assert_eq!(result.point, array![origin, 0.0]);
    assert_eq!(result.history[0].predicted_reduction, 1.0);
    assert_eq!(result.history[0].actual_reduction, Some(1.0));
    Ok(())
}

/// Reject conflicting curvature providers before calling the objective.
#[test]
fn invalid_providers_do_not_start_a_solve() -> Result<()> {
    let result = trust_region(
        &mut |_: ArrayView1<'_, f64>| panic!("unexpected objective call"),
        array![0.0].view(),
        &PointBounds::new(array![-1.0], array![1.0])?,
        &TrustRegionOptions::default(),
        None,
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![[1.0]])),
        Some(&mut |_, v| Ok(v.to_owned())),
        None,
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    Ok(())
}
