//! Linear-programming hull membership: labels, categorical scores, lower-dimensional point sets, and work counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_regions::{
    GeometryWorkPolicy, LinearProgrammingMembershipOptions, is_in_convex_hull_linear_programming,
};
use ndarray::{Array2, array};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of `tests/data/reference-vectors`.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a number, including the tagged nonfinite form of the reference vectors.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "not a number: {value}");
    match value["value"].as_str().unwrap() {
        "nan" => f64::NAN,
        "positive_infinity" => f64::INFINITY,
        "negative_infinity" => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other}"),
    }
}

/// Decode a matrix of numbers with `width` columns; it can have zero rows.
fn matrix(value: &Value, width: usize) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), width), |(i, j)| number(&rows[i][j]))
}

/// Linear-programming membership reproduces the DesignOptPy labels and categorical scores exactly.
///
/// The cases are a triangle, a segment in three coordinates, a single point, and zero queries.
/// Scores are `-1` (feasible), `1` (certified infeasible), or NaN (inconclusive); NaN matches only NaN.
/// Regression: a wrong mapping of feasibility or of the infeasibility certificate, or a full-dimensional
/// assumption that rejects segments and single points.
#[test]
fn linear_programming_membership_matches_designoptpy_reference_vectors() {
    let options = LinearProgrammingMembershipOptions::default();
    let policy = GeometryWorkPolicy::default();
    for case in reference_vectors("G169-linear-programming-membership.json")["cases"]
        .as_array()
        .unwrap()
    {
        let name = case["name"].as_str().unwrap();
        let width = case["dimension"].as_u64().unwrap() as usize;
        let result = is_in_convex_hull_linear_programming(
            matrix(&case["hull_points"], width).view(),
            matrix(&case["query_points"], width).view(),
            &options,
            &policy,
        )
        .unwrap();
        let labels: Vec<bool> = case["inside"]
            .as_array()
            .unwrap()
            .iter()
            .map(|label| label.as_bool().unwrap())
            .collect();
        assert_eq!(result.is_inside.to_vec(), labels, "{name}");
        let scores: Vec<f64> = case["score"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        assert_eq!(result.score.len(), scores.len(), "{name}");
        for (actual, expected) in result.score.iter().zip(&scores) {
            assert!(
                actual == expected || (actual.is_nan() && expected.is_nan()),
                "{name}: {actual} vs {expected}"
            );
        }
    }
}

/// Each query row solves exactly one program, and zero query rows solve none.
///
/// Regression: work counts that disagree with the programs actually solved.
#[test]
fn linear_programming_membership_counts_one_program_per_query() {
    let options = LinearProgrammingMembershipOptions::default();
    let policy = GeometryWorkPolicy::default();
    let triangle = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let queries = array![[0.2, 0.3], [0.6, 0.4], [0.0, 0.0], [0.8, 0.8]];
    let result =
        is_in_convex_hull_linear_programming(triangle.view(), queries.view(), &options, &policy)
            .unwrap();
    assert_eq!(result.linear_programs, 4);
    let empty = is_in_convex_hull_linear_programming(
        triangle.view(),
        Array2::<f64>::zeros((0, 2)).view(),
        &options,
        &policy,
    )
    .unwrap();
    assert_eq!((empty.linear_programs, empty.pivots), (0, 0));
    assert!(empty.is_inside.is_empty() && empty.score.is_empty());
}

/// Programs over the hull vertices only keep the labels of queries far from the boundary.
///
/// The square has an extra interior point, which the reduced programs leave out.
/// Regression: the reduced program changes clear labels.
#[test]
fn hull_vertices_only_keeps_clear_labels() {
    let policy = GeometryWorkPolicy::default();
    let square = array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
    let queries = array![[0.5, 0.25], [2.0, 2.0]];
    let all = is_in_convex_hull_linear_programming(
        square.view(),
        queries.view(),
        &LinearProgrammingMembershipOptions::default(),
        &policy,
    )
    .unwrap();
    let vertices = is_in_convex_hull_linear_programming(
        square.view(),
        queries.view(),
        &LinearProgrammingMembershipOptions {
            hull_vertices_only: true,
            ..LinearProgrammingMembershipOptions::default()
        },
        &policy,
    )
    .unwrap();
    assert_eq!(all.is_inside.to_vec(), vec![true, false]);
    assert_eq!(vertices.is_inside, all.is_inside);
}
