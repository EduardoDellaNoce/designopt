//! Protect the returned simplex evidence: Phase-I candidates, the verified certificate, multipliers, and rays.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use ndarray::{Array1, Array2};
use serde_json::Value;

/// Read a JSON number, or a nonfinite number in the `{"state": "nonfinite"}` form of the reference vectors.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        Some("nan") => f64::NAN,
        _ => panic!("expected a number: {value}"),
    }
}

/// Read a JSON array of numbers as an owned vector.
fn numbers(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(number)
        .collect()
}

/// Read a JSON array of rows as a matrix with `columns` columns; an empty array gives zero rows.
fn matrix(value: &Value, columns: usize) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = value
        .as_array()
        .expect("JSON rows")
        .iter()
        .map(numbers)
        .collect();
    Array2::from_shape_fn((rows.len(), columns), |(i, j)| rows[i][j])
}

/// Return true for the `{"state": "unavailable"}` form of an absent value.
fn unavailable(value: &Value) -> bool {
    value["state"].as_str() == Some("unavailable")
}

/// Assert that two vectors agree within the relative tolerance `relative` and the absolute floor `1e-12`.
fn assert_close(actual: &Array1<f64>, expected: &Array1<f64>, relative: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            (a - b).abs() <= relative * b.abs() + 1e-12,
            "{label}: {actual} != {expected}"
        );
    }
}

/// The native simplex returns the evidence of its status, as DesignOptPy does for the same programs.
///
/// The cases come from `tests/data/reference-vectors/G087-simplex-certificates.json`, which DesignOptPy `simplex`
/// wrote. Each case compares the status exactly. An `optimal` case compares the caller-unit multipliers and
/// `evidence.dual_lower_bound` (relative `1e-9`). An `infeasible` case compares the verified certificate (multipliers
/// and contradiction, relative `1e-8`) and the verdict pattern of `infeasibility_candidates` exactly. A
/// `numerical_error` case checks invariants only: one or two listed candidates and none verified, because the native
/// guarded tableau can end Phase I in another basis than the DesignOptPy tableau. An `unbounded` case compares the ray
/// divided by its largest magnitude (absolute `1e-12`). In every case a certificate, when present, equals the last
/// listed candidate, and a case without candidates or a certificate in the vectors has none. Separation values are
/// internal units and are not compared. Relative comparisons also allow the absolute floor `1e-12`.
///
/// Regression: the native result drops failed candidates, reports evidence for another status, or diverges from DesignOptPy.
#[test]
fn simplex_candidates_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G087-simplex-certificates.json");
    let text = std::fs::read_to_string(&path).expect("reference vector file");
    let document: Value = serde_json::from_str(&text).expect("strict JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let linear = numbers(&case["linear"]);
        let n = linear.len();
        let mut program = LinearProgram::new(
            linear,
            ProgramBounds::new(numbers(&case["lower"]), numbers(&case["upper"])).unwrap(),
        )
        .unwrap();
        program.constant = number(&case["constant"]);
        program.constraints = LinearConstraints::new(
            matrix(&case["inequality_matrix"], n),
            numbers(&case["inequality_rhs"]),
            matrix(&case["equality_matrix"], n),
            numbers(&case["equality_rhs"]),
        )
        .unwrap();
        let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
        let expected = &case["expected"];
        let status = expected["status"].as_str().expect("status");
        assert_eq!(result.status.as_str(), status, "{name}: {result:#?}");
        let candidates = &result.infeasibility_candidates;
        let verdicts: Vec<bool> = candidates
            .iter()
            .map(|candidate| candidate.contradiction.is_some())
            .collect();
        if let Some(certificate) = &result.infeasibility_certificate {
            let last = candidates
                .last()
                .expect("a certificate has a listed candidate");
            assert_eq!(
                Some(certificate.contradiction),
                last.contradiction,
                "{name}"
            );
            assert_eq!(
                certificate.inequality_multipliers, last.inequality_multipliers,
                "{name}"
            );
            assert_eq!(
                certificate.equality_multipliers, last.equality_multipliers,
                "{name}"
            );
        }
        match status {
            "optimal" => {
                assert_close(
                    &result.inequality_multipliers,
                    &numbers(&expected["inequality_multipliers"]),
                    1e-9,
                    name,
                );
                assert_close(
                    &result.equality_multipliers,
                    &numbers(&expected["equality_multipliers"]),
                    1e-9,
                    name,
                );
                let bound = result.evidence.dual_lower_bound.expect("dual lower bound");
                let wanted = number(&expected["dual_lower_bound"]);
                assert!(
                    (bound - wanted).abs() <= 1e-9 * wanted.abs(),
                    "{name}: {bound}"
                );
            }
            "infeasible" => {
                let wanted: Vec<bool> = expected["candidate_verdicts"]
                    .as_array()
                    .expect("verdicts")
                    .iter()
                    .map(|verdict| verdict.as_bool().expect("Boolean verdict"))
                    .collect();
                assert_eq!(verdicts, wanted, "{name}: {candidates:#?}");
                let certificate = result
                    .infeasibility_certificate
                    .as_ref()
                    .expect("verified certificate");
                let model = &expected["infeasibility_certificate"];
                assert_close(
                    &certificate.inequality_multipliers,
                    &numbers(&model["inequality_multipliers"]),
                    1e-8,
                    name,
                );
                assert_close(
                    &certificate.equality_multipliers,
                    &numbers(&model["equality_multipliers"]),
                    1e-8,
                    name,
                );
                let wanted = number(&model["contradiction"]);
                assert!(
                    (certificate.contradiction - wanted).abs() <= 1e-8 * wanted.abs(),
                    "{name}: {}",
                    certificate.contradiction
                );
            }
            "numerical_error" => {
                assert!(
                    (1..=2).contains(&candidates.len()),
                    "{name}: {candidates:#?}"
                );
                assert!(verdicts.iter().all(|verdict| !verdict), "{name}");
                assert!(result.infeasibility_certificate.is_none(), "{name}");
            }
            "unbounded" => {
                let ray = result.unbounded_ray.as_ref().expect("verified ray");
                let largest = ray.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                let normalized = ray.mapv(|v| v / largest);
                let wanted = numbers(&expected["normalized_unbounded_ray"]);
                assert_eq!(normalized.len(), wanted.len(), "{name}");
                for (a, b) in normalized.iter().zip(&wanted) {
                    assert!((a - b).abs() <= 1e-12, "{name}: {normalized}");
                }
            }
            other => panic!("{name}: unexpected status {other}"),
        }
        if expected["candidates"]
            .as_array()
            .is_some_and(|listed| listed.is_empty())
        {
            assert!(candidates.is_empty(), "{name}: {candidates:#?}");
        }
        if unavailable(&expected["infeasibility_certificate"]) {
            assert!(result.infeasibility_certificate.is_none(), "{name}");
        }
    }
}
