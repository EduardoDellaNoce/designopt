//! Protect the weighted nonlinear violation measure and the equality weight of feasible-start
//! recovery.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignOptError;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, FeasibleStartOptions, NonlinearConstraints,
    feasible_start, nonlinear_constraint_violation,
};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

/// Read a JSON array of finite numbers as an owned vector.
fn numbers(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .expect("a JSON array")
            .iter()
            .map(|entry| entry.as_f64().expect("a finite JSON number")),
    )
}

/// The weighted violation measure reproduces `sum(max(c, 0)) + w * sum(h^2)` of the DesignOptPy reference vectors.
#[test]
fn violation_measure_matches_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G119-nonlinear-constraint-violation.json");
    let text = std::fs::read_to_string(path).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let residuals =
            ConstraintResiduals::new(numbers(&case["inequality"]), numbers(&case["equality"]))
                .unwrap();
        let weight = case["equality_residual_weight"].as_f64().unwrap();
        let expected = case["violation"].as_f64().unwrap();
        let actual = nonlinear_constraint_violation(&residuals, weight).unwrap();
        assert!(
            (actual - expected).abs() <= 1e-15 * expected.abs(),
            "weight {weight}: {actual} against {expected}"
        );
    }
    let residuals = ConstraintResiduals::new(array![1.0], array![]).unwrap();
    assert_eq!(
        nonlinear_constraint_violation(&residuals, -1.0),
        Err(DesignOptError::InvalidInput(
            "equality_residual_weight must be finite and nonnegative".into()
        ))
    );
}

/// A zero equality weight ignores a finite equality whose square overflows.
#[test]
fn zero_equality_weight_ignores_overflowing_equalities() {
    // `h^2` overflows to `+inf`, so `0 * inf` would give NaN at `w = 0`.
    let residuals = ConstraintResiduals::new(array![0.5], array![1e200]).unwrap();
    assert_eq!(nonlinear_constraint_violation(&residuals, 0.0), Ok(0.5));
    assert_eq!(
        nonlinear_constraint_violation(&residuals, 1.0),
        Ok(f64::INFINITY)
    );
}

/// The recovery equality weight moves the compromise design of an incompatible constraint pair.
#[test]
fn recovery_weight_moves_the_compromise_design() {
    let bounds = PointBounds::new(array![0.0], array![3.0]).unwrap();
    // Recovery minimizes `(2 - x - t)_+^2 + w (x - 1 - t)_+^2`, whose minimum is near `(2 + w) / (1 + w)`.
    for (weight, expected) in [(3.0, 1.25), (1.0, 1.5)] {
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![2.0 - x[0]], array![x[0] - 1.0])
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 1, 1e-6).unwrap(),
        )
        .unwrap();
        let options = FeasibleStartOptions {
            random_restarts: 0,
            equality_residual_weight: weight,
            ..Default::default()
        };
        let result =
            feasible_start(array![0.0].view(), &bounds, &mut constraints, &options).unwrap();
        assert!(
            (result.point[0] - expected).abs() <= 1e-4,
            "weight {weight}: point {}",
            result.point[0]
        );
        assert_eq!(result.feasible, Some(false));
    }
    let mut calls = 0_usize;
    let mut residuals = |x: ArrayView1<'_, f64>| {
        calls += 1;
        ConstraintResiduals::new(array![2.0 - x[0]], array![x[0] - 1.0])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 1, 1e-6).unwrap(),
    )
    .unwrap();
    let options = FeasibleStartOptions {
        equality_residual_weight: 0.0,
        ..Default::default()
    };
    let error =
        feasible_start(array![0.0].view(), &bounds, &mut constraints, &options).unwrap_err();
    drop(constraints);
    assert_eq!(
        error,
        DesignOptError::InvalidInput("equality_residual_weight must be finite and positive".into())
    );
    assert_eq!(calls, 0);
}
