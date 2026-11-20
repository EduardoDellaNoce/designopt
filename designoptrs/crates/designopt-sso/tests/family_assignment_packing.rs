//! Protect the relabeling of companion column blocks and the packing of pattern values against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_sso::family::*;
use ndarray::Array2;
use serde_json::Value;
use std::path::Path;

/// Read one reference vector file of this crate's test data.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file exists");
    serde_json::from_str(&text).expect("reference vector file is JSON")
}

/// Decode a nonnegative integer vector.
fn labels(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("label array")
        .iter()
        .map(|label| label.as_u64().expect("nonnegative label") as usize)
        .collect()
}

/// Decode a matrix stored as `{shape: [rows, columns], data: row-major values}`.
fn matrix(value: &Value) -> Array2<f64> {
    let shape = labels(&value["shape"]);
    let data = value["data"]
        .as_array()
        .expect("matrix data")
        .iter()
        .map(|entry| entry.as_f64().expect("finite value"))
        .collect();
    Array2::from_shape_vec((shape[0], shape[1]), data).expect("matrix shape matches its data")
}

/// Relabeling gives the DesignOptPy labels and moves each companion block with its group.
///
/// Every case of `G055-canonicalize-with-arrays.json` gives the same labels and matrices (exact),
/// or an input error where DesignOptPy raises `ValueError` (error class only). The copy omits the
/// cases of the former label-index error: the blocks now follow the label rank, and
/// `G326-canonicalize-gapped-labels.json` covers gapped labels.
/// Regression: blocks stay in the old order after relabeling, or invalid blocks pass silently.
#[test]
fn relabeling_moves_companion_blocks_with_their_groups() {
    let file = reference_vectors("G055-canonicalize-with-arrays.json");
    for case in file["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let arrays: Vec<Array2<f64>> = case["arrays"]
            .as_array()
            .expect("companion arrays")
            .iter()
            .map(matrix)
            .collect();
        let views: Vec<_> = arrays.iter().map(|array| array.view()).collect();
        let result = canonicalize_assignment_with_arrays(&labels(&case["labels"]), &views);
        if case.get("error").is_some() {
            assert!(
                matches!(result, Err(DesignOptError::InvalidInput(_))),
                "{name}: expected an input error, got {result:?}"
            );
            continue;
        }
        let (assignment, reordered) = result.unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = &case["expected"];
        assert_eq!(assignment.groups(), labels(&expected["groups"]), "{name}");
        let expected_arrays: Vec<Array2<f64>> = expected["arrays"]
            .as_array()
            .expect("expected arrays")
            .iter()
            .map(matrix)
            .collect();
        assert_eq!(reordered, expected_arrays, "{name}");
    }
}

/// Gapped labels move each companion block by the rank of its label, as DesignOptPy does.
///
/// Every case of `G326-canonicalize-gapped-labels.json` gives the same labels and matrices (exact):
/// labels `[9, 5, 9]` with `[[50, 51, 90, 91]]` give `[0, 1, 0]` and `[[90, 91, 50, 51]]`, and labels
/// `[7, 3, 7, 4]` give the result of `[2, 0, 2, 1]`. A column count that is not a multiple of the label
/// count is an input error with the DesignOptPy message.
/// Regression: gapped labels raise, or a block moves by label value instead of rank.
#[test]
fn gapped_labels_match_reference_vectors() {
    let file = reference_vectors("G326-canonicalize-gapped-labels.json");
    for case in file["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let arrays: Vec<Array2<f64>> = case["arrays"]
            .as_array()
            .expect("companion arrays")
            .iter()
            .map(matrix)
            .collect();
        let views: Vec<_> = arrays.iter().map(|array| array.view()).collect();
        let result = canonicalize_assignment_with_arrays(&labels(&case["labels"]), &views);
        let expected = &case["expected"];
        if let Some(message) = expected.get("message") {
            assert_eq!(expected["error_class"], "input", "{name}");
            match result {
                Err(DesignOptError::InvalidInput(actual)) => assert_eq!(actual, *message, "{name}"),
                other => panic!("{name}: expected an input error, got {other:?}"),
            }
            continue;
        }
        let (assignment, reordered) = result.unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(assignment.groups(), labels(&expected["groups"]), "{name}");
        let expected_arrays: Vec<Array2<f64>> = expected["arrays"]
            .as_array()
            .expect("expected arrays")
            .iter()
            .map(matrix)
            .collect();
        assert_eq!(reordered, expected_arrays, "{name}");
    }
}

/// Decode Boolean pattern rows.
fn patterns(value: &Value) -> Vec<Vec<bool>> {
    value
        .as_array()
        .expect("pattern rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("pattern row")
                .iter()
                .map(|entry| {
                    entry
                        .as_u64()
                        .map_or_else(|| entry.as_bool().expect("Boolean entry"), |bit| bit == 1)
                })
                .collect()
        })
        .collect()
}

/// Decode a finite real vector.
fn vector(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("vector")
        .iter()
        .map(|entry| entry.as_f64().expect("finite value"))
        .collect()
}

/// Assert an input error with the DesignOptPy message of `case["error"]`.
fn assert_input_error<T: std::fmt::Debug>(
    name: &str,
    case: &Value,
    result: designopt_core::Result<T>,
) {
    let message = case["error"]["message"].as_str().expect("error message");
    match result {
        Err(DesignOptError::InvalidInput(actual)) => assert_eq!(actual, message, "{name}"),
        other => panic!("{name}: expected the input error {message:?}, got {other:?}"),
    }
}

/// Packing gives the DesignOptPy vectors for supplied and generated assignments and several inputs.
///
/// Every case of `G056-vectors-for-assignment-schemes.json` gives the same assignments and packed
/// vectors (exact), or an input error with the same message where DesignOptPy raises `ValueError`.
/// The cases cover one and two components, two value inputs, supplied, missing, and empty assignment
/// lists, an all-false row, and every documented error.
/// Regression: wrong block order, missing generated schemes, one input packed for all, or a duplicate
/// row accepted.
#[test]
fn packing_matches_reference_vectors() {
    let file = reference_vectors("G056-vectors-for-assignment-schemes.json");
    for case in file["single_cases"].as_array().expect("single cases") {
        let name = case["name"].as_str().expect("case name");
        let assignment =
            AssignmentScheme::new(labels(&case["assignment"])).expect("canonical labels");
        let values = matrix(&case["values"]);
        let result =
            vectors_for_assignment_scheme(&assignment, &patterns(&case["patterns"]), values.view());
        if case.get("error").is_some() {
            assert_input_error(name, case, result);
            continue;
        }
        let packed = result.unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(packed.to_vec(), vector(&case["expected"]), "{name}");
    }
    for case in file["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let n_variants = labels(&case["n_variants"]);
        let patterns_by_component: Vec<Vec<Vec<bool>>> = case["patterns_by_component"]
            .as_array()
            .expect("component patterns")
            .iter()
            .map(patterns)
            .collect();
        let values: Vec<Vec<Array2<f64>>> = case["values_by_input"]
            .as_array()
            .expect("value inputs")
            .iter()
            .map(|input| {
                input
                    .as_array()
                    .expect("component matrices")
                    .iter()
                    .map(matrix)
                    .collect()
            })
            .collect();
        let values_by_input: Vec<Vec<_>> = values
            .iter()
            .map(|input| input.iter().map(|array| array.view()).collect())
            .collect();
        let assignments: Option<Vec<Option<Vec<AssignmentScheme>>>> =
            case["assignments_by_component"].as_array().map(|entries| {
                entries
                    .iter()
                    .map(|entry| {
                        entry.as_array().map(|rows| {
                            rows.iter()
                                .map(|row| {
                                    AssignmentScheme::new(labels(row)).expect("canonical labels")
                                })
                                .collect()
                        })
                    })
                    .collect()
            });
        let result = vectors_for_assignment_schemes(
            &n_variants,
            &patterns_by_component,
            &values_by_input,
            assignments.as_deref(),
        );
        if case.get("error").is_some() {
            assert_input_error(name, case, result);
            continue;
        }
        let components = result.unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = case["expected"].as_array().expect("expected components");
        assert_eq!(components.len(), expected.len(), "{name}");
        for (component, expected) in components.iter().zip(expected) {
            let expected_assignments: Vec<Vec<usize>> = expected["assignments"]
                .as_array()
                .expect("expected assignments")
                .iter()
                .map(labels)
                .collect();
            let actual_assignments: Vec<Vec<usize>> = component
                .assignments
                .iter()
                .map(|assignment| assignment.groups().to_vec())
                .collect();
            assert_eq!(actual_assignments, expected_assignments, "{name}");
            let expected_values: Vec<Vec<Vec<f64>>> = expected["values_by_assignment"]
                .as_array()
                .expect("expected values")
                .iter()
                .map(|inputs| {
                    inputs
                        .as_array()
                        .expect("packed inputs")
                        .iter()
                        .map(vector)
                        .collect()
                })
                .collect();
            let actual_values: Vec<Vec<Vec<f64>>> = component
                .values_by_assignment
                .iter()
                .map(|inputs| inputs.iter().map(|packed| packed.to_vec()).collect())
                .collect();
            assert_eq!(actual_values, expected_values, "{name}");
        }
    }
}

/// Packing rejects a supplied assignment whose width differs from the declared variant count.
///
/// The component declares three variants, has no pattern row and no value input, and receives the
/// two-variant assignment `[0, 0]`. DesignOptPy raises the same width error for a pattern matrix of
/// shape `(0, 3)`.
/// Regression: an empty pattern collection skips the width check, and the call returns the
/// two-variant assignment for a three-variant component.
#[test]
fn assignment_width_must_match_the_declared_variant_count() {
    let assignment = AssignmentScheme::new(vec![0, 0]).expect("canonical labels");
    let supplied = [Some(vec![assignment])];
    let result = vectors_for_assignment_schemes(&[3], &[Vec::new()], &[], Some(&supplied));
    match result {
        Err(DesignOptError::InvalidInput(message)) => assert_eq!(
            message,
            "patterns must be a binary matrix matching assignment width"
        ),
        other => panic!("expected the assignment width error, got {other:?}"),
    }
}
