//! Diagonal covariance matrix adaptation evolution strategy (CMA-ES).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::population::*;
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Compare one scalar, including exact agreement when the reference is zero.
fn check(actual: f64, expected: &Value) {
    let expected = expected.as_f64().unwrap();
    assert!(
        (actual - expected).abs() <= 1e-13 * expected.abs(),
        "{actual} versus {expected}"
    );
}

/// Zero observed steps isolate the different learning rates and the variance floor.
#[test]
fn zero_steps_match_designoptpy() {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G070-cma-diagonal.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let vector = |key: &str| {
            Array1::from_vec(serde_json::from_value(case["problem"][key].clone()).unwrap())
        };
        let bounds = DesignBox::new(vector("lower"), vector("upper")).unwrap();
        let input = &case["options"];
        let options = CovarianceMatrixAdaptationOptions {
            covariance: serde_json::from_value(input["covariance"].clone()).unwrap(),
            max_iterations: serde_json::from_value(input["max_iterations"].clone()).unwrap(),
            population_size: serde_json::from_value(input["population_size"].clone()).unwrap(),
            initial_step_size: input["initial_step_size"].as_f64().unwrap(),
            ..Default::default()
        };
        assert_eq!(options.covariance.as_str(), input["covariance"]);
        let result = covariance_matrix_adaptation(
            &mut |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x.dot(&x)) },
            &bounds,
            vector("initial_design").view(),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            None,
        )
        .unwrap();
        assert_eq!(result.status.status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        let Some(PopulationDetails::CovarianceMatrixAdaptation {
            starting_covariance,
            covariance,
            step_size,
            ..
        }) = &result.history[0].details
        else {
            panic!("missing covariance evidence")
        };
        check(*step_size, &case["step_size"]);
        for (matrix, key) in [
            (starting_covariance, "starting_covariance"),
            (covariance, "covariance"),
        ] {
            let rows = case[key].as_array().unwrap();
            if rows[0].is_array() {
                assert_eq!(matrix.shape(), &[rows.len(), rows.len()]);
                for ((i, j), value) in matrix
                    .view()
                    .into_dimensionality::<ndarray::Ix2>()
                    .unwrap()
                    .indexed_iter()
                {
                    check(*value, &rows[i][j]);
                }
            } else {
                assert_eq!(matrix.shape(), &[rows.len()]);
                for (i, expected) in rows.iter().enumerate() {
                    check(matrix[i], expected);
                }
            }
        }
    }
}

/// Both entry points learn coordinate scales and omit the fixed coordinate.
#[test]
fn diagonal_adaptation_finds_the_scaled_quadratic_minimum() {
    let bounds = DesignBox::new(array![0., 2., 0.], array![1., 2., 1.]).unwrap();
    let initial = array![0.9, 2., 0.75];
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        assert_eq!(x[1], 2.);
        Ok((x[0] - 0.25).powi(2) + 10_000.0 * (x[2] - 0.5).powi(2))
    };
    let options = CovarianceMatrixAdaptationOptions {
        covariance: CovarianceMode::Diagonal,
        ..Default::default()
    };
    let plain = covariance_matrix_adaptation(
        &mut objective,
        &bounds,
        initial.view(),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        None,
    )
    .unwrap();
    let domain = covariance_matrix_adaptation_with_domain(
        &mut PopulationProblem::new(&mut objective, &bounds),
        initial.view(),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert!(plain.success && domain.success);
    assert!(plain.objective_value.unwrap() < 1e-10);
    assert_eq!(plain.point, domain.point);
    assert_eq!(plain.counts.objective, 1 + 6 * plain.n_iterations);
    assert_eq!(domain.counts.objective, plain.counts.objective);
    for details in [
        &plain.history.last().unwrap().details,
        &domain.history.last().unwrap().details,
    ] {
        let Some(PopulationDetails::CovarianceMatrixAdaptation {
            free_indices,
            covariance,
            step_size,
            ..
        }) = details
        else {
            panic!("missing covariance evidence")
        };
        assert_eq!(free_indices, &[0, 2]);
        assert_eq!(covariance.shape(), &[2]);
        assert!(covariance[0] > covariance[1] && covariance[1] > 0.);
        assert!(step_size * covariance[0].sqrt() <= options.point_tolerance);
    }
}
