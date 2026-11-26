//! Behavior tests of the Pareto lesson: the archive lies on the constrained front, the hypervolume targets stop or
//! do not stop the search as documented, and the front check matches the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_examples::pareto_search_demo::{
    EXACT_FRONT_HYPERVOLUME, HYPERVOLUME_REFERENCE_POINT, ParetoDemoOptions, check_front,
    pareto_search_demo,
};
use ndarray::Array2;
use serde_json::Value;

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return a JSON matrix of numbers as a `(k, 2)` array; `[]` gives a `(0, 2)` array.
fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), 2), |(i, j)| rows[i][j].as_f64().unwrap())
}

/// Assert that two optional numbers agree: both `None`, or within relative `1e-12` (absolute `1e-15` near zero).
fn assert_close(actual: Option<f64>, expected: Option<f64>, what: &str) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(e)) => assert!(
            (a - e).abs() <= 1e-12 * e.abs() + 1e-15,
            "{what}: {a} differs from {e}"
        ),
        _ => panic!("{what}: {actual:?} differs from {expected:?}"),
    }
}

/// A short seeded search returns a nonempty feasible archive near the analytical front.
///
/// Fixture: seed 1, 20 generations, the default population of 40. Expected: a nonempty archive and a useful
/// completion; every archive design has `x1 >= 0.25 - 1e-6`; the archive hypervolume is at most the exact value
/// `1251/1536` (plus `1e-12`); the largest front residual is below `0.05`.
///
/// Regression: infeasible rows in the archive, or a hypervolume above the analytical maximum.
#[test]
fn pareto_demo_archive_lies_on_the_constrained_front() {
    let demo = pareto_search_demo(
        &ParetoDemoOptions {
            max_iterations: 20,
            ..Default::default()
        },
        1,
    )
    .unwrap();
    assert!(demo.pareto_designs.nrows() > 0);
    assert!(demo.useful_completion);
    assert!(
        demo.pareto_designs
            .column(0)
            .iter()
            .all(|&x1| x1 >= 0.25 - 1e-6)
    );
    let hypervolume = demo.front.archive_hypervolume.unwrap();
    assert!(
        hypervolume <= EXACT_FRONT_HYPERVOLUME + 1e-12,
        "{hypervolume}"
    );
    let residual = demo.front.front_residual.unwrap();
    assert!(residual < 0.05, "{residual}");
}

/// A reachable hypervolume target stops the search as a success; an unreachable one does not.
///
/// Fixture: seed 1; target 0.8 with 30 generations, and target 0.82 with 5 generations. Expected: the first run
/// ends with `objective_threshold`, success, and a final hypervolume of at least 0.8; the second ends with
/// `max_iterations` and no success.
///
/// Regression: an unreachable target reported as reached, or a reached target that does not stop the search.
#[test]
fn pareto_demo_hypervolume_targets() {
    let reachable = pareto_search_demo(
        &ParetoDemoOptions {
            max_iterations: 30,
            hypervolume_target: Some(0.8),
            ..Default::default()
        },
        1,
    )
    .unwrap();
    assert_eq!(reachable.status, "objective_threshold");
    assert!(reachable.solver_success);
    assert!(
        reachable
            .final_hypervolume
            .is_some_and(|value| value >= 0.8)
    );
    let unreachable = pareto_search_demo(
        &ParetoDemoOptions {
            max_iterations: 5,
            hypervolume_target: Some(0.82),
            ..Default::default()
        },
        1,
    )
    .unwrap();
    assert_eq!(unreachable.status, "max_iterations");
    assert!(!unreachable.solver_success);
}

/// The front check reproduces the DesignOptPy values for three archives.
///
/// Fixture: `G105-front-checks.json`: one design off the front, four designs on the front, and an empty archive
/// (`[]`, read as a `(0, 2)` array), with the constants of the lesson. Tolerance: relative `1e-12`; unavailable
/// values exactly.
///
/// Regression: a front residual or hypervolume of another formula, or a value instead of `None` for an empty
/// archive.
#[test]
fn front_checks_match_reference_vectors() {
    let vectors = reference_vector("G105-front-checks.json");
    let constants = &vectors["constants"];
    assert_eq!(
        constants["EXACT_FRONT_HYPERVOLUME"].as_f64(),
        Some(EXACT_FRONT_HYPERVOLUME)
    );
    let reference: Vec<f64> = constants["HYPERVOLUME_REFERENCE_POINT"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    assert_eq!(reference, HYPERVOLUME_REFERENCE_POINT);
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let check = check_front(
            matrix(&case["pareto_designs"]).view(),
            matrix(&case["pareto_objectives"]).view(),
        )
        .unwrap();
        let expected = &case["expected"];
        assert_close(
            check.front_design_deviation,
            expected["front_design_deviation"].as_f64(),
            name,
        );
        assert_close(
            check.front_residual,
            expected["front_residual"].as_f64(),
            name,
        );
        assert_close(
            check.archive_hypervolume,
            expected["archive_hypervolume"].as_f64(),
            name,
        );
    }
}
