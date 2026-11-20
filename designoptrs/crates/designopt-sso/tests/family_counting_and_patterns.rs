//! Protect the Bell-number result and the commonality-pattern orders against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_sso::family::*;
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

/// Decode a vector of exact nonnegative counts.
fn counts(value: &Value) -> Vec<u128> {
    value
        .as_array()
        .expect("count array")
        .iter()
        .map(|count| u128::from(count.as_u64().expect("count fits u64")))
        .collect()
}

/// The Bell result gives the DesignOptPy number, final Stirling row, and complete table.
///
/// Every case of `G057-stirling-table.json` (`n = 0..6`) matches exactly. `stirling_numbers` and
/// `bell_number` return the row and the number of the same result. A Bell number above `u128` is an error.
/// Regression: a missing table, a leading `S(n, 0)` zero in the row, a wrong `n = 0` convention, or a
/// silently wrapped count.
#[test]
fn bell_result_matches_reference_vectors() {
    let file = reference_vectors("G057-stirling-table.json");
    for case in file["cases"].as_array().expect("cases") {
        let n = case["n_elements"].as_u64().expect("set size") as usize;
        let result = compute_bell_number(n).unwrap();
        let expected = BellNumberResult {
            number: u128::from(case["number"].as_u64().expect("Bell number fits u64")),
            stirling_row: counts(&case["stirling_row"]),
            stirling_table: case["stirling_table"]
                .as_array()
                .expect("table rows")
                .iter()
                .map(counts)
                .collect(),
        };
        assert_eq!(result, expected, "n = {n}");
        assert_eq!(
            stirling_numbers(n).unwrap(),
            expected.stirling_row,
            "n = {n}"
        );
        assert_eq!(bell_number(n).unwrap(), expected.number, "n = {n}");
    }
    // The documented exact range: B(42) fits u128, and B(43) is an error instead of a rounded count.
    assert!(compute_bell_number(42).is_ok());
    assert!(matches!(
        compute_bell_number(43),
        Err(designopt_core::DesignOptError::Numerical(_))
    ));
}

/// Both pattern orders give the DesignOptPy rows, with and without singletons.
///
/// Every case of `G058-commonality-pattern-order.json` (`n = 0..4`, both switches) matches exactly,
/// for the lazy iterator and the collecting function.
/// Regression: the order switch has no effect, or the unsorted order is not Boolean-product order.
#[test]
fn pattern_order_matches_reference_vectors() {
    let file = reference_vectors("G058-commonality-pattern-order.json");
    for case in file["cases"].as_array().expect("cases") {
        let n = case["n_variants"].as_u64().expect("variant count") as usize;
        let exclude = case["exclude_singletons"]
            .as_bool()
            .expect("singleton switch");
        let sort = case["sort_by_shared_count"]
            .as_bool()
            .expect("order switch");
        let expected: Vec<Vec<bool>> = case["patterns"]
            .as_array()
            .expect("pattern rows")
            .iter()
            .map(|row| {
                row.as_array()
                    .expect("pattern row")
                    .iter()
                    .map(|entry| entry.as_bool().expect("Boolean entry"))
                    .collect()
            })
            .collect();
        let label = format!("n = {n}, exclude_singletons = {exclude}, sort = {sort}");
        assert_eq!(
            CommonalityPatternIter::with_order(n, exclude, sort).collect::<Vec<_>>(),
            expected,
            "{label}"
        );
        assert_eq!(
            all_commonality_patterns_with_order(n, exclude, sort).unwrap(),
            expected,
            "{label}"
        );
    }
}
