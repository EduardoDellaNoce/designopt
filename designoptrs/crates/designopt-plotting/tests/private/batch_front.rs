//! Private tests of the non-dominated front of the batch cost view against DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::non_dominated_runs;
use serde_json::Value;
use std::path::Path;

/// Decode one number of a reference vector: a JSON number or a `nonfinite` tag.
fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| match value.get("value").and_then(Value::as_str) {
            Some("nan") => f64::NAN,
            Some("positive_infinity") => f64::INFINITY,
            Some("negative_infinity") => f64::NEG_INFINITY,
            _ => panic!("unexpected vector number {value}"),
        })
}

/// `non_dominated_runs` reproduces every case of `G040-non-dominated-front.json`: distinct costs, a
/// cost tie, a measure tie, an exact duplicate (both tied runs are kept, in case order, after the
/// cheaper run), and a NaN measure (left out). Indices compare exactly.
///
/// Regression: a wrong non-dominated set, or only the first of two exactly tied runs kept.
#[test]
fn non_dominated_runs_match_the_reference_vector() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G040-non-dominated-front.json");
    let vector: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("vector exists"))
            .expect("vector is JSON");
    for case in vector["cases"].as_array().expect("cases") {
        let values = |key: &str| -> Vec<f64> {
            case["inputs"][key]
                .as_array()
                .expect("list")
                .iter()
                .map(number)
                .collect()
        };
        let expected: Vec<usize> = case["expected"]["indices"]
            .as_array()
            .expect("indices")
            .iter()
            .map(|index| index.as_u64().expect("index") as usize)
            .collect();
        assert_eq!(
            non_dominated_runs(&values("measure"), &values("evaluations")),
            expected,
            "{}",
            case["name"]
        );
    }
}
