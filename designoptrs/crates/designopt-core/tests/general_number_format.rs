//! Protect the general number format that progress records share with DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::format_general;
use serde_json::Value;
use std::path::Path;

/// Decode one reference value: a JSON number, or the tag `{"state": "nonfinite", "value": NAME}`.
fn reference_value(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// `format_general(value, precision)` writes the text of Python `'%.*g' % (precision, value)` for every case
/// of the reference file. The comparison is exact string equality; the file holds no tolerance.
///
/// Regression: a record text that differs from DesignOptPy, a wrong exponent form (`e6` instead of `e+06`),
/// a lost negative zero, a rounding that chose the notation before rounding (`999.5` at 3 digits), or a
/// formatter panic for a precision above 65535.
#[test]
fn general_format_matches_the_reference_texts() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G014-format-general.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let value = reference_value(&case["value"]);
        let precision = usize::try_from(case["precision"].as_u64().unwrap()).unwrap();
        let expected = case["expected"].as_str().unwrap();
        assert_eq!(
            format_general(value, precision),
            expected,
            "value {value:?}, precision {precision}"
        );
    }
}
