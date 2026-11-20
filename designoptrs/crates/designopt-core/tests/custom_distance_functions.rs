//! Protect the distance functions (custom metrics) of the four region selectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    BoundarySelectionOptions, DesignOptError, DistanceFunction, DistanceMetric,
    DistanceMetricSource, Result, boundary_samples_with, closest_points_with_different_labels_with,
    select_max_distance_with, sort_min_distance_with,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use serde_json::Value;
use std::path::Path;

/// Return the weighted city-block distance `|x1 - y1| + 10 * |x2 - y2|` from every row of `first` to every row
/// of `second`. This is the distance function of the DesignOptPy reference vectors.
fn weighted_city_block(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    Ok(Array2::from_shape_fn(
        (first.nrows(), second.nrows()),
        |(i, j)| {
            (first[[i, 0]] - second[[j, 0]]).abs() + 10.0 * (first[[i, 1]] - second[[j, 1]]).abs()
        },
    ))
}

/// Return an asymmetric one-coordinate distance: an upward step `b > a` costs `3 * (b - a)`, a downward step
/// costs `a - b`. Entry `(i, j)` goes from row `i` of `first` (`a`) to row `j` of `second` (`b`).
fn uphill_distance(first: ArrayView2<'_, f64>, second: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    Ok(Array2::from_shape_fn(
        (first.nrows(), second.nrows()),
        |(i, j)| {
            let (from, to) = (first[[i, 0]], second[[j, 0]]);
            if to > from {
                3.0 * (to - from)
            } else {
                from - to
            }
        },
    ))
}

/// Decode a nonempty matrix of numbers.
fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    let width = rows[0].as_array().unwrap().len();
    Array2::from_shape_fn((rows.len(), width), |(i, j)| rows[i][j].as_f64().unwrap())
}

/// Decode a vector of Booleans.
fn booleans(value: &Value) -> Array1<bool> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_bool().unwrap())
        .collect()
}

/// Decode a vector of zero-based indices.
fn indices(value: &Value) -> Array1<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_u64().unwrap() as usize)
        .collect()
}

/// The four selectors with the weighted city-block distance function reproduce the DesignOptPy reference
/// vectors, and they report the requested pairs as work and no named metric.
///
/// Tolerances, from the file description: indices and masks exact, path distances relative `1e-12`.
/// Pair counts: farthest-point selection `n_query * n_reference + (count - 1) * n_query`, the path `n * n`, and
/// the opposite-label selector `n_negative * n_positive` per selection of the boundary union.
/// Regression: a distance function ignored or rejected, a selection rule changed by the metric form, or work
/// counts that omit the function calls.
#[test]
fn distance_function_selectors_match_designoptpy_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G182-distance-function-selectors.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);
    let mut distance = weighted_city_block;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        match case["selector"].as_str().unwrap() {
            "select_max_distance" => {
                let reference = matrix(&case["reference"]);
                let query = matrix(&case["query"]);
                let count = case["count"].as_u64().unwrap() as usize;
                let result = select_max_distance_with(
                    reference.view(),
                    query.view(),
                    Some(count),
                    case["normalize_dimensions"].as_bool().unwrap(),
                    &mut distance,
                )
                .unwrap();
                assert_eq!(result.indices, indices(&case["selected"]), "{name}");
                assert_eq!(
                    result.distance_evaluations,
                    query.nrows() * reference.nrows() + (count - 1) * query.nrows(),
                    "{name}"
                );
                assert!(result.effective_metric.is_none(), "{name}");
            }
            "sort_min_distance" => {
                assert_eq!(case["initial_starts"]["state"], "unavailable", "{name}");
                let query = matrix(&case["query"]);
                let result = sort_min_distance_with(
                    query.view(),
                    None,
                    case["normalize_dimensions"].as_bool().unwrap(),
                    &mut distance,
                )
                .unwrap();
                assert_eq!(result.order, indices(&case["order"]), "{name}");
                let expected = case["path_distance"].as_array().unwrap();
                assert_eq!(result.path_distance.len(), expected.len(), "{name}");
                for (actual, expected) in result.path_distance.iter().zip(expected) {
                    let expected = expected.as_f64().unwrap();
                    assert!(
                        (actual - expected).abs() <= 1e-12 * expected.abs(),
                        "{name}: {actual} vs {expected}"
                    );
                }
                assert_eq!(result.distance_evaluations, query.nrows() * query.nrows());
                assert!(result.effective_metric.is_none(), "{name}");
            }
            "closest_points_with_different_labels" => {
                let labels = booleans(&case["labels"]);
                let result = closest_points_with_different_labels_with(
                    matrix(&case["samples"]).view(),
                    labels.view(),
                    &mut distance,
                    BoundarySelectionOptions::default().maximum_pairwise_distances,
                )
                .unwrap();
                assert_eq!(result.selected, booleans(&case["selected"]), "{name}");
                let positive = labels.iter().filter(|label| **label).count();
                assert_eq!(
                    result.pairwise_evaluations,
                    positive * (labels.len() - positive),
                    "{name}"
                );
                assert!(result.effective_metrics.is_empty(), "{name}");
            }
            "boundary_samples" => {
                let labels = booleans(&case["labels"]);
                let names = case["metrics"].as_array().unwrap();
                let mut options = BoundarySelectionOptions {
                    metrics: Vec::new(),
                    ..BoundarySelectionOptions::default()
                };
                let mut functions = 0;
                for metric in names {
                    match metric.as_str().unwrap() {
                        "distance-function" => functions += 1,
                        "euclidean" => options
                            .metrics
                            .push(DistanceMetricSource::Supplied(DistanceMetric::Euclidean)),
                        other => panic!("{name}: unexpected metric {other}"),
                    }
                }
                assert_eq!(functions, 1, "{name}");
                let mut list: [&mut dyn DistanceFunction; 1] = [&mut distance];
                let result = boundary_samples_with(
                    matrix(&case["samples"]).view(),
                    labels.view(),
                    &options,
                    &mut list,
                )
                .unwrap();
                assert_eq!(result.selected, booleans(&case["selected"]), "{name}");
                let positive = labels.iter().filter(|label| **label).count();
                assert_eq!(
                    result.pairwise_evaluations,
                    names.len() * positive * (labels.len() - positive),
                    "{name}"
                );
                assert_eq!(
                    result.effective_metrics.len(),
                    options.metrics.len(),
                    "{name}"
                );
            }
            other => panic!("{name}: unknown selector {other}"),
        }
    }
}

/// The selectors pass the documented rows as `first` and `second`, and they use the returned matrix as it is.
///
/// With the asymmetric `uphill_distance`, the expected results follow the DesignOptPy call order. DesignOptPy
/// gives the same three results with the same function:
/// - Path through `[0], [1], [3]`: from row 2, the steps `3 -> 1` (2) and `1 -> 0` (1) give the longest segment
///   2, which beats start 0 (`0 -> 1 -> 3`, longest segment 6). Order `[2, 1, 0]`, path `[0, 2, 1]`. A mirrored
///   upper triangle would give `[0, 1, 2]` and `[0, 3, 6]`.
/// - Opposite labels for the positive row `[0]` and the negative rows `[1]` and `[-1]`: the negative rows are
///   `first`, so the distances to the positive row are 1 and 3, and the positive row marks the negative row 1.
///   Mask `[true, true, false]`; the reversed order would mark row 2.
/// - Farthest point from the reference `[0]` for the queries `[1]` and `[-1]`: the queries are `first`, so
///   their distances are 1 and 3, and query 1 comes first. Order `[1, 0]`.
///
/// Regression: swapped arguments, or a symmetrized matrix, which change the result of an asymmetric function.
#[test]
fn distance_functions_receive_rows_in_the_documented_argument_order() {
    let mut distance = uphill_distance;
    let path = sort_min_distance_with(
        array![[0.0], [1.0], [3.0]].view(),
        None,
        false,
        &mut distance,
    )
    .unwrap();
    assert_eq!(path.order, array![2, 1, 0]);
    assert_eq!(path.path_distance, array![0.0, 2.0, 1.0]);
    let boundary = closest_points_with_different_labels_with(
        array![[0.0], [1.0], [-1.0]].view(),
        array![true, false, false].view(),
        &mut distance,
        None,
    )
    .unwrap();
    assert_eq!(boundary.selected, array![true, true, false]);
    let selection = select_max_distance_with(
        array![[0.0]].view(),
        array![[1.0], [-1.0]].view(),
        None,
        false,
        &mut distance,
    )
    .unwrap();
    assert_eq!(selection.indices, array![1, 0]);
}

/// The selectors check every matrix of a distance function and propagate its errors unchanged.
///
/// A matrix of another shape is `InvalidInput`. A NaN or a negative distance is `Numerical`. An `Evaluation`
/// error of the function reaches the caller with its message.
/// Regression: a malformed or undefined distance used for a selection, or a callback error replaced.
#[test]
fn distance_function_results_are_checked() {
    let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]];
    let labels = array![true, false, false];
    let mut wrong_shape = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        Ok(Array2::zeros((1, 1)))
    };
    let mut not_a_number =
        |first: ArrayView2<'_, f64>, second: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            Ok(Array2::from_elem((first.nrows(), second.nrows()), f64::NAN))
        };
    let mut negative =
        |first: ArrayView2<'_, f64>, second: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            Ok(Array2::from_elem((first.nrows(), second.nrows()), -1.0))
        };
    let mut failing = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        Err(DesignOptError::Evaluation("model failed".into()))
    };

    let shape = sort_min_distance_with(samples.view(), None, false, &mut wrong_shape);
    assert!(
        matches!(shape, Err(DesignOptError::InvalidInput(_))),
        "{shape:?}"
    );
    let undefined = closest_points_with_different_labels_with(
        samples.view(),
        labels.view(),
        &mut not_a_number,
        None,
    );
    assert!(
        matches!(undefined, Err(DesignOptError::Numerical(_))),
        "{undefined:?}"
    );
    let below_zero =
        select_max_distance_with(samples.view(), samples.view(), None, false, &mut negative);
    assert!(
        matches!(below_zero, Err(DesignOptError::Numerical(_))),
        "{below_zero:?}"
    );
    let mut list: [&mut dyn DistanceFunction; 1] = [&mut failing];
    let failed = boundary_samples_with(
        samples.view(),
        labels.view(),
        &BoundarySelectionOptions::default(),
        &mut list,
    );
    assert_eq!(
        failed.unwrap_err(),
        DesignOptError::Evaluation("model failed".into())
    );
}
