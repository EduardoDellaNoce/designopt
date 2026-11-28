//! Protect the position conversion between a full list and its masked subset.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, IndexBaseDirection, IndexQuery, convert_index_base};
use ndarray::{Array1, Array2, array};
use serde_json::Value;
use std::path::Path;

/// Decode a `(rows, columns)` shape.
fn shape(value: &Value) -> (usize, usize) {
    let sizes = value.as_array().unwrap();
    (
        sizes[0].as_u64().unwrap() as usize,
        sizes[1].as_u64().unwrap() as usize,
    )
}

/// Decode a matrix of the given shape, so a matrix without rows keeps its column count.
fn matrix<T>(
    value: &Value,
    (rows, columns): (usize, usize),
    entry: impl Fn(&Value) -> T,
) -> Array2<T> {
    let nested = value.as_array().unwrap();
    assert_eq!(nested.len(), rows);
    Array2::from_shape_fn((rows, columns), |(i, j)| entry(&nested[i][j]))
}

/// Decode the nonempty nested lists of a query, whose shape the lists give.
fn query_shape(value: &Value) -> (usize, usize) {
    let rows = value.as_array().unwrap();
    (rows.len(), rows[0].as_array().unwrap().len())
}

/// Decode a position: a zero-based index, or the tag `{"state": "unavailable"}` as None.
fn position(value: &Value) -> Option<usize> {
    match value.as_u64() {
        Some(position) => Some(position as usize),
        None => {
            assert_eq!(value["state"], "unavailable", "unknown position {value}");
            None
        }
    }
}

/// `convert_index_base` returns the DesignOptPy positions and masks of every reference case exactly: both
/// directions, a full position outside the subset, a sorted subset order, several queries in one row, an empty
/// subset, and Boolean queries with padding of shorter columns.
///
/// Regression: reversed order, lost repetitions, padding replaced by invented positions, or a full position
/// outside the subset reported as a position.
#[test]
fn index_conversion_matches_designoptpy_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G189-index-base-conversion.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let is_in_subset: Array1<bool> = case["is_in_subset"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry.as_bool().unwrap())
            .collect();
        let direction = IndexBaseDirection::from_name(case["direction"].as_str().unwrap()).unwrap();
        let query_value = &case["index_query"];
        let positions = matrix(query_value, query_shape(query_value), |entry| {
            entry.as_u64().map(|value| value as usize)
        });
        let mask = matrix(query_value, query_shape(query_value), Value::as_bool);
        let result = match case["query_kind"].as_str().unwrap() {
            "positions" => convert_index_base(
                is_in_subset.view(),
                IndexQuery::Positions(positions.mapv(Option::unwrap).view()),
                direction,
            ),
            "mask" => convert_index_base(
                is_in_subset.view(),
                IndexQuery::Mask(mask.mapv(Option::unwrap).view()),
                direction,
            ),
            other => panic!("{name}: unknown query kind {other}"),
        }
        .unwrap();
        let expected_positions = matrix(
            &case["positions"],
            shape(&case["positions_shape"]),
            position,
        );
        let expected_mask = matrix(&case["mask"], shape(&case["mask_shape"]), |entry| {
            entry.as_bool().unwrap()
        });
        assert_eq!(result.positions, expected_positions, "{name}");
        assert_eq!(result.mask, expected_mask, "{name}");
    }
}

/// `convert_index_base` rejects an empty mask, a position at or above the source length, and a Boolean query
/// with another row count than the source list. The direction names follow the choice-name rule: case and `_`
/// variants name a direction, and a name with spaces names none.
///
/// Regression: ambiguous or out-of-range inputs accepted, or a near miss of a direction name accepted.
#[test]
fn index_conversion_rejects_invalid_inputs() {
    let mask = array![true, false, true, false, true];
    let invalid = [
        convert_index_base(
            Array1::<bool>::from_elem(0, false).view(),
            IndexQuery::Positions(array![[0_usize]].view()),
            IndexBaseDirection::FullToSubset,
        ),
        convert_index_base(
            mask.view(),
            IndexQuery::Positions(array![[0_usize], [3]].view()),
            IndexBaseDirection::SubsetToFull,
        ),
        convert_index_base(
            mask.view(),
            IndexQuery::Positions(array![[5_usize]].view()),
            IndexBaseDirection::FullToSubset,
        ),
        convert_index_base(
            mask.view(),
            IndexQuery::Mask(array![[true], [false], [true], [false], [true]].view()),
            IndexBaseDirection::SubsetToFull,
        ),
    ];
    for result in invalid {
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{result:?}"
        );
    }
    for direction in [
        IndexBaseDirection::SubsetToFull,
        IndexBaseDirection::FullToSubset,
    ] {
        assert_eq!(
            IndexBaseDirection::from_name(direction.as_str()),
            Some(direction)
        );
    }
    assert_eq!(
        IndexBaseDirection::from_name("Subset_To_Full"),
        Some(IndexBaseDirection::SubsetToFull)
    );
    assert_eq!(IndexBaseDirection::from_name("subset to full"), None);
}
