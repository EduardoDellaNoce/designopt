//! Protect the shared replicate-statistics contract of DesignOptRs and DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_sso::batch::{
    DescriptiveStatistics, descriptive_statistics, paired_difference_statistics,
};
use serde_json::Value;
use std::path::Path;

/// Relative tolerance of the float fields.
const RELATIVE_TOLERANCE: f64 = 1e-12;
/// Absolute tolerance of the float fields, for values near zero.
const ABSOLUTE_TOLERANCE: f64 = 1e-15;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Decode one tagged observation: a number, `None` for the unavailable tag, or NaN and the infinities
/// for the nonfinite tags.
fn observation(value: &Value) -> Option<f64> {
    if let Some(number) = value.as_f64() {
        return Some(number);
    }
    match (value["state"].as_str(), value["value"].as_str()) {
        (Some("unavailable"), _) => None,
        (Some("nonfinite"), Some("nan")) => Some(f64::NAN),
        (Some("nonfinite"), Some("positive_infinity")) => Some(f64::INFINITY),
        (Some("nonfinite"), Some("negative_infinity")) => Some(f64::NEG_INFINITY),
        _ => panic!("unknown observation {value}"),
    }
}

/// Decode a list of tagged observations.
fn observations(value: &Value) -> Vec<Option<f64>> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(observation)
        .collect()
}

/// Decode a list of `[case, reference]` pairs of tagged observations.
fn pairs(value: &Value) -> Vec<(Option<f64>, Option<f64>)> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|pair| (observation(&pair[0]), observation(&pair[1])))
        .collect()
}

/// Compare one optional field with its tagged expected value: unavailable exactly, floats within the
/// tolerances of this file.
fn assert_field(name: &str, actual: Option<f64>, expected: &Value) {
    match (actual, observation(expected)) {
        (None, None) => {}
        (Some(actual), Some(expected)) => assert!(
            (actual - expected).abs() <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * expected.abs(),
            "{name}: {actual} differs from {expected}"
        ),
        (actual, expected) => panic!("{name}: {actual:?} differs from {expected:?}"),
    }
}

/// Compare every field of one statistics record with the expected record of the file.
fn assert_statistics(actual: &DescriptiveStatistics, expected: &Value) {
    assert_eq!(actual.count as u64, expected["count"].as_u64().unwrap());
    assert_eq!(actual.missing as u64, expected["missing"].as_u64().unwrap());
    assert_field("mean", actual.mean, &expected["mean"]);
    assert_field(
        "sample_variance",
        actual.sample_variance,
        &expected["sample_variance"],
    );
    assert_field(
        "standard_error",
        actual.standard_error,
        &expected["standard_error"],
    );
    assert_field("minimum", actual.minimum, &expected["minimum"]);
    assert_field("maximum", actual.maximum, &expected["maximum"]);
}

/// The statistics and their error messages equal the DesignOptPy values of the G205 vector.
///
/// Fixture: `G205-replicate-statistics.json`, written from `designoptpy.sso.descriptive_statistics` and
/// `paired_difference_statistics`: four observation lists (hand-checkable moments, an unavailable
/// observation, no observation, and a small spread at a large offset), one list of pairs with an
/// incomplete pair, and two error cases (a NaN observation and an infinite pair member). Tolerance: floats
/// relative `1e-12` plus absolute `1e-15`; counts, unavailable fields, and messages exactly. The message
/// is the `String` payload of `DesignOptError::InvalidInput`, not the `Display` text with its
/// `invalid input: ` prefix.
///
/// Regression: the two implementations disagree on the shared statistics contract that tutorial 10 uses.
#[test]
fn descriptive_statistics_match_the_python_reference_vectors() {
    let vector = reference_vector("G205-replicate-statistics.json");
    for case in vector["descriptive_statistics"].as_array().unwrap() {
        let statistics = descriptive_statistics(observations(&case["values"])).unwrap();
        assert_statistics(&statistics, &case["expected"]);
    }
    for case in vector["paired_difference_statistics"].as_array().unwrap() {
        let statistics = paired_difference_statistics(pairs(&case["pairs"])).unwrap();
        assert_statistics(&statistics, &case["expected"]);
    }
    for case in vector["errors"].as_array().unwrap() {
        let result = match case["function"].as_str().unwrap() {
            "descriptive_statistics" => descriptive_statistics(observations(&case["input"])),
            "paired_difference_statistics" => paired_difference_statistics(pairs(&case["input"])),
            other => panic!("unknown function {other}"),
        };
        match result {
            Err(DesignOptError::InvalidInput(message)) => {
                assert_eq!(message, case["message"].as_str().unwrap());
            }
            other => panic!("expected an input error, not {other:?}"),
        }
    }
}
