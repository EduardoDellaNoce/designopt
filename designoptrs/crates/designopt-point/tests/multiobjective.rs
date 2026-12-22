//! Check reference geometry and exclusive hypervolume against the DesignOptPy reference.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::multiobjective::{
    achievement_scalarizing_function, hypervolume_contributions, ideal_point, nadir_estimate,
    normalize_by_intercepts, reference_directions,
};
use ndarray::{Array1, Array2, ArrayD, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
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

fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
        rows[i][j].as_f64().unwrap()
    })
}

fn evaluate(case: &Value) -> Result<Option<ArrayD<f64>>> {
    let objectives = || matrix(&case["objectives"]);
    let reference = || vector(&case["reference"]);
    Ok(Some(match case["function"].as_str().unwrap() {
        "reference_directions" => reference_directions(
            case["n_objectives"].as_u64().unwrap() as usize,
            case["partitions"].as_u64().unwrap() as usize,
            case["inner_partitions"].as_u64().map(|p| p as usize),
        )?
        .into_dyn(),
        "ideal_point" => ideal_point(objectives().view())?.into_dyn(),
        "nadir_estimate" => nadir_estimate(objectives().view())?.into_dyn(),
        "normalize_by_intercepts" => normalize_by_intercepts(objectives().view())?.into_dyn(),
        "achievement_scalarizing_function" => achievement_scalarizing_function(
            objectives().view(),
            reference().view(),
            vector(&case["weights"]).view(),
            case["augmentation"].as_f64().unwrap_or(0.),
        )?
        .into_dyn(),
        "hypervolume_contributions" => {
            return Ok(hypervolume_contributions(
                matrix(&case["front"]).view(),
                reference().view(),
                None,
                None,
            )?
            .map(Array1::into_dyn));
        }
        name => panic!("unexpected function {name}"),
    }))
}

/// Keep shapes, ordering, unavailable results and rejection behavior from the reference.
#[test]
fn multiobjective_reference_vectors() {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G063-multiobjective.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let result = evaluate(case);
        if case.get("error").is_some() {
            assert!(result.is_err(), "{case}");
            continue;
        }
        let expected = &case["expected"];
        if expected["state"] == "unavailable" {
            assert!(result.unwrap().is_none(), "{case}");
            continue;
        }
        let actual = result.unwrap().unwrap();
        if expected[0].is_array() {
            let expected = matrix(expected).into_dyn();
            if case["function"] == "normalize_by_intercepts" {
                assert_eq!(actual.shape(), expected.shape());
                for (value, target) in actual.iter().zip(expected) {
                    assert!(
                        (value - target).abs() <= 1e-14 * target.abs(),
                        "{case}: {actual}"
                    );
                }
            } else {
                assert_eq!(actual, expected, "{case}");
            }
        } else {
            assert_eq!(actual, vector(expected).into_dyn(), "{case}");
        }
    }
}

/// Uniform samples must count only regions dominated by one row.
#[test]
fn sampling_is_reproducible_and_approximates_known_strips() {
    let rows = Array2::eye(4);
    let reference = Array1::from_elem(4, 3.);
    let run = || {
        hypervolume_contributions(
            rows.view(),
            reference.view(),
            Some(100_000),
            Some(&mut ChaCha8Rng::seed_from_u64(3)),
        )
        .unwrap()
        .unwrap()
    };
    let first = run();
    assert_eq!(run(), first);
    assert!(first.iter().all(|&x| (x - 2.).abs() < 0.2));
}

/// A zero sample count or a random source without a sample count must fail before an empty return.
#[test]
fn empty_front_validates_controls_and_preserves_known_shapes() {
    let rows = Array2::zeros((0, 2));
    let reference = array![2., 2.];
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    assert!(hypervolume_contributions(rows.view(), reference.view(), Some(0), None).is_err());
    assert!(
        hypervolume_contributions(rows.view(), reference.view(), None, Some(&mut rng)).is_err()
    );
    assert!(
        hypervolume_contributions(rows.view(), reference.view(), None, None)
            .unwrap()
            .unwrap()
            .is_empty()
    );
    assert_eq!(normalize_by_intercepts(rows.view()).unwrap(), rows);
    assert!(ideal_point(rows.view()).is_err());
    assert!(nadir_estimate(rows.view()).is_err());
}
