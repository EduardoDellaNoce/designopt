//! Private helpers of the population stage views against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{connector_sample, stack_note};
use serde_json::Value;
use std::path::Path;

/// Read one reference vector of this crate.
fn vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return the number of a JSON value.
fn number(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

/// The connector sample and the stack count follow DesignOptPy.
///
/// Fixture: `G101-connector-sample.json` (counts 0, 5, 12, 13, 25, 100) and
/// `G101-stack-count.json` (no stack, one stack of 100 members, 74 kept and 26 discarded designs,
/// a crowd below five percent, and a reversed pair of three variables). Samples and note texts
/// compare exactly; note anchors with absolute tolerance `1e-12`.
///
/// Regression: a different sample of the joined decisions, or a different stack rule (tolerance,
/// threshold, group counts, or anchor) than DesignOptPy.
#[test]
fn connector_sample_and_stack_counts_match_the_reference_vectors() {
    for case in vector("G101-connector-sample.json")["cases"]
        .as_array()
        .expect("cases")
    {
        let count = case["count"].as_u64().expect("count") as usize;
        let expected: Vec<usize> = case["sample"]
            .as_array()
            .expect("sample")
            .iter()
            .map(|v| v.as_u64().expect("index") as usize)
            .collect();
        assert_eq!(connector_sample(count), expected, "count {count}");
    }
    for case in vector("G101-stack-count.json")["cases"]
        .as_array()
        .expect("cases")
    {
        let pair: Vec<usize> = case["pair"]
            .as_array()
            .expect("pair")
            .iter()
            .map(|v| v.as_u64().expect("index") as usize)
            .collect();
        let ranges: Vec<f64> = case["ranges"]
            .as_array()
            .expect("ranges")
            .iter()
            .map(number)
            .collect();
        let groups: Vec<(String, Vec<[f64; 2]>)> = case["groups"]
            .as_array()
            .expect("groups")
            .iter()
            .map(|group| {
                let points = group["points"]
                    .as_array()
                    .expect("points")
                    .iter()
                    .map(|row| [number(&row[pair[0]]), number(&row[pair[1]])])
                    .collect();
                (group["name"].as_str().expect("name").to_string(), points)
            })
            .collect();
        let borrowed: Vec<(&str, Vec<[f64; 2]>)> = groups
            .iter()
            .map(|(name, points)| (name.as_str(), points.clone()))
            .collect();
        let note = stack_note(&borrowed, [ranges[pair[0]], ranges[pair[1]]]);
        let name = case["name"].as_str().expect("name");
        match &case["note"] {
            Value::Null => assert!(note.is_none(), "{name}: unexpected note {note:?}"),
            expected => {
                let note = note.unwrap_or_else(|| panic!("{name}: missing note"));
                assert_eq!(
                    note.text,
                    expected["text"].as_str().expect("text"),
                    "{name}"
                );
                for (axis, value) in note.at.iter().enumerate() {
                    assert!(
                        (value - number(&expected["at"][axis])).abs() <= 1e-12,
                        "{name}: anchor {:?}",
                        note.at
                    );
                }
            }
        }
    }
}
