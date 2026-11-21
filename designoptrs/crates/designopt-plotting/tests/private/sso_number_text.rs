//! Private tests of the number text of the SSO views: agreement with DesignOptPy and the
//! four-digit rule.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{math_number, number, percent_text, three_digits, time_unit};
use std::path::Path;

/// Read the number-text reference vector of this crate.
fn vectors() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G015-number-text.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a reference float, with the plan tags for nonfinite values.
fn float(value: &serde_json::Value) -> f64 {
    match value {
        serde_json::Value::Object(tag) => match tag["value"].as_str() {
            Some("nan") => f64::NAN,
            Some("positive_infinity") => f64::INFINITY,
            Some("negative_infinity") => f64::NEG_INFINITY,
            other => panic!("unknown tag {other:?}"),
        },
        other => other.as_f64().unwrap(),
    }
}

/// `three_digits`, `math_number` (plain-text power form), `percent_text`, and `time_unit` give
/// the texts of the DesignOptPy helpers (`G015-number-text.json`); texts compare exactly and
/// factors with relative tolerance 1e-15.
///
/// Regression: number formats that differ from DesignOptPy.
#[test]
fn number_text_matches_the_reference_vectors() {
    let vectors = vectors();
    for case in vectors["three_digits"].as_array().unwrap() {
        let value = float(&case["value"]);
        assert_eq!(
            three_digits(value),
            case["text"].as_str().unwrap(),
            "three_digits({value})"
        );
    }
    for case in vectors["math_number"].as_array().unwrap() {
        let value = float(&case["value"]);
        assert_eq!(
            math_number(value),
            case["text"].as_str().unwrap(),
            "math_number({value})"
        );
    }
    for case in vectors["percent_text"].as_array().unwrap() {
        let share = float(&case["share"]);
        assert_eq!(
            percent_text(share),
            case["text"].as_str().unwrap(),
            "percent_text({share})"
        );
    }
    for case in vectors["time_unit"].as_array().unwrap() {
        let longest = float(&case["longest"]);
        let (factor, unit) = time_unit(longest);
        let expected = float(&case["factor"]);
        assert!(
            (factor - expected).abs() <= 1e-15 * expected.abs(),
            "time_unit({longest}) factor {factor}"
        );
        assert_eq!(unit, case["unit"].as_str().unwrap(), "time_unit({longest})");
    }
}

/// Values that round to 1000 or more below 10 000 read as whole numbers with three significant
/// digits in `three_digits`, `math_number`, and `number`; from 10 000 on the e notation or the
/// power form stays. The table is the G328 table of the P20 specification, exact.
///
/// Regression: e notation such as `1.23e+03` for a value below 10 000.
#[test]
fn four_digit_values_are_written_without_e_notation() {
    let table: [(f64, &str, &str, &str); 12] = [
        (999.4, "999", "999", "999"),
        (999.5, "1000", "1000", "1000"),
        (999.7, "1000", "1000", "1000"),
        (1000.0, "1000", "1000", "1000"),
        (1234.5, "1230", "1230", "1230"),
        (1245.0, "1240", "1240", "1240"),
        (1500.0, "1500", "1500", "1500"),
        (-1234.5, "-1230", "-1230", "-1230"),
        (9994.0, "9990", "9990", "9990"),
        (9999.7, "10000", "10000", "10000"),
        (10000.0, "1.00e+04", "1.00 × 10^4", "1.00 × 10^4"),
        (12345.0, "1.23e+04", "1.23 × 10^4", "1.23 × 10^4"),
    ];
    for (value, digits, math, caption) in table {
        assert_eq!(three_digits(value), digits, "three_digits({value})");
        assert_eq!(math_number(value), math, "math_number({value})");
        assert_eq!(number(value), caption, "number({value})");
    }
}
