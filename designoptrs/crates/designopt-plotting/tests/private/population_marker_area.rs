//! Protect the marker-area rule of the population views against the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::population_stages::marker_area;
use serde_json::Value;
use std::path::Path;

/// Every marker-area case of `G129-population-matrix-pairs.json` gives the recorded current and
/// next marker areas (square points) for its initial population size: 30 up to 40 members, then
/// `max(8, 30 sqrt(40 / count))`, and 0.8 of it for the next population.
///
/// Fixture: the counts 10, 40, 41, 400, and 10000 of the file. Relative tolerance `1e-12`.
/// Regression: markers that crowd a large population or shrink a small one, or a second copy of
/// the rule that drifts from the stage views.
#[test]
fn marker_areas_match_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G129-population-matrix-pairs.json");
    let file: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in file["marker_area_cases"].as_array().unwrap() {
        let area = marker_area(case["population_size"].as_u64().unwrap() as usize);
        for (actual, key) in [(area, "current_area"), (0.8 * area, "next_area")] {
            let expected = case[key].as_f64().unwrap();
            assert!(
                (actual - expected).abs() <= 1e-12 * expected,
                "{case}: {key} {actual}"
            );
        }
    }
}
