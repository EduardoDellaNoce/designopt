//! Protect damped secant updates and coordinate-wise representable progress.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::{DesignOptError, Result};
use designopt_point::differentiation::{
    BfgsSkipReason, bfgs_inverse_update, bfgs_inverse_update_with_record,
    damped_bfgs_hessian_update, is_negligible_step,
};
use ndarray::{Array1, Array2, array};
use serde_json::Value;

/// Decode a JSON number or a nonfinite tag of the reference vectors.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unexpected tag {value}");
    match value["value"].as_str().expect("nonfinite value") {
        "nan" => f64::NAN,
        "positive_infinity" => f64::INFINITY,
        "negative_infinity" => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other}"),
    }
}

/// Decode a JSON vector.
fn vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(number)
        .collect()
}

/// Decode a JSON matrix stored as a list of rows.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = value
        .as_array()
        .expect("JSON rows")
        .iter()
        .map(vector)
        .collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
}

/// Compare one scalar with the reference: nonfinite values exactly, finite values within relative `1e-12`.
fn assert_close(actual: f64, expected: f64, label: &str) {
    if expected.is_finite() {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(f64::MIN_POSITIVE),
            "{label}: {actual} != {expected}"
        );
    } else {
        assert!(
            actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
            "{label}: {actual} != {expected}"
        );
    }
}

/// Compare one matrix entry by entry within `1e-12 * max(1, |b|)`.
fn assert_matrix_close(actual: &Array2<f64>, expected: &Array2<f64>, label: &str) {
    assert_eq!(actual.dim(), expected.dim(), "{label}");
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            "{label}: {actual} != {expected}"
        );
    }
}

/// A positive secant pair preserves symmetry and maps the displacement to its gradient change.
#[test]
fn direct_update_satisfies_the_undamped_secant_equation() -> Result<()> {
    let original = Array2::eye(2);
    let step = array![1.0, 0.0];
    let change = array![2.0, 1.0];
    let (updated, record) = damped_bfgs_hessian_update(&original, step.view(), change.view())?;
    assert!(!record.skipped);
    assert_eq!(record.damping, 1.0);
    let expected = array![[2.0, 1.0], [1.0, 1.5]];
    assert!(
        updated
            .iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert!(
        updated
            .dot(&step)
            .iter()
            .zip(&change)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert_eq!(updated[(0, 1)], updated[(1, 0)]);
    assert_eq!(original, Array2::<f64>::eye(2));
    Ok(())
}

/// Weak or negative curvature uses a positive damped secant pair instead of rejecting the update.
#[test]
fn direct_update_damps_weak_and_negative_curvature() -> Result<()> {
    for change in [-1.0, 2e-8, 1e-200] {
        let (updated, record) =
            damped_bfgs_hessian_update(&Array2::eye(1), array![1.0].view(), array![change].view())?;
        assert!(!record.skipped);
        assert!(record.damping < 1.0);
        assert!((updated[(0, 0)] - 0.2).abs() < 1e-14);
    }
    let (_, record) =
        damped_bfgs_hessian_update(&Array2::eye(1), array![1.0].view(), array![-1.0].view())?;
    assert!((record.damping - 0.4).abs() < 1e-14);
    Ok(())
}

/// Zero displacement and nonpositive model curvature keep the model. Overflow is a numerical error.
#[test]
fn skipped_model_updates_and_nonfinite_arithmetic_have_distinct_signals() -> Result<()> {
    for (matrix, step) in [(array![[1.0]], array![0.0]), (array![[-1.0]], array![1.0])] {
        let (updated, record) =
            damped_bfgs_hessian_update(&matrix, step.view(), array![1.0].view())?;
        assert!(record.skipped);
        assert_eq!(updated, matrix);
    }
    assert!(matches!(
        damped_bfgs_hessian_update(
            &Array2::eye(2),
            array![1.0, 0.0].view(),
            array![1.0, 1e200].view(),
        ),
        Err(DesignOptError::Numerical(_))
    ));
    let (unchanged, applied) =
        bfgs_inverse_update(&Array2::eye(1), array![1.0].view(), array![2.0].view(), 1.1)?;
    assert!(!applied);
    assert_eq!(unchanged, Array2::<f64>::eye(1));
    Ok(())
}

/// One large reference coordinate cannot hide a meaningful displacement in another coordinate.
#[test]
fn step_classification_uses_each_coordinate_spacing_and_inclusive_threshold() -> Result<()> {
    let reference = array![[1.0, 1e6], [0.5, 2e6]];
    let (_, _, tolerance) = is_negligible_step(array![0.0, 0.0].view(), reference.view())?;
    assert_eq!(
        tolerance,
        array![10.0 * f64::EPSILON, 10.0 * (2e6_f64.next_up() - 2e6)]
    );
    assert!(!is_negligible_step(array![1e-10, 0.0].view(), reference.view())?.0);
    assert!(is_negligible_step(tolerance.view(), reference.view())?.0);
    let mut above = tolerance.clone();
    above[0] = above[0].next_up();
    assert!(!is_negligible_step(above.view(), reference.view())?.0);
    assert_eq!(
        is_negligible_step(array![].view(), Array2::zeros((0, 0)).view())?,
        (true, 0.0, array![])
    );
    Ok(())
}

/// Stable norms retain tiny and large finite diagnostic magnitudes independently of the decision.
#[test]
fn step_diagnostics_preserve_representable_extreme_scales() -> Result<()> {
    let (small, norm, _) =
        is_negligible_step(array![3e200, 4e200].view(), array![[0.0, 0.0]].view())?;
    assert!(!small);
    assert!((norm / 5e200 - 1.0).abs() < 1e-14);
    let (small, norm, tolerance) = is_negligible_step(
        array![f64::from_bits(1)].view(),
        Array2::zeros((0, 1)).view(),
    )?;
    assert!(small);
    assert_eq!(norm, f64::from_bits(1));
    assert_eq!(tolerance[0], 10.0 * f64::from_bits(1));
    let (small, norm, tolerance) =
        is_negligible_step(array![1.0].view(), array![[f64::MAX]].view())?;
    assert!(small && norm.is_finite() && tolerance[0].is_infinite());
    Ok(())
}

/// Invalid dimensions, nonfinite values, and asymmetric matrices return explicit input errors.
#[test]
fn invalid_secant_and_step_inputs_return_errors() -> Result<()> {
    for (matrix, step, change) in [
        (Array2::zeros((0, 0)), array![], array![]),
        (Array2::eye(2), array![1.0], array![1.0]),
        (Array2::eye(2), array![1.0, 0.0], array![1.0]),
        (
            array![[1.0, 1.0], [0.0, 1.0]],
            array![1.0, 0.0],
            array![2.0, 1.0],
        ),
        (array![[f64::NAN]], array![1.0], array![1.0]),
        (Array2::eye(1), array![f64::INFINITY], array![1.0]),
    ] {
        assert!(matches!(
            damped_bfgs_hessian_update(&matrix, step.view(), change.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    assert!(is_negligible_step(array![0.0].view(), array![[0.0, 1.0]].view()).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(is_negligible_step(array![value].view(), array![[0.0]].view()).is_err());
        assert!(is_negligible_step(array![0.0].view(), array![[value]].view()).is_err());
    }
    Ok(())
}

/// The inverse BFGS update record names each skip reason and rebuilds the reference terms.
///
/// The cases come from `tests/data/reference-vectors/G078-bfgs-inverse-update-record.json`, which
/// DesignOptPy wrote: applied updates with and without terms, `no-change` for a zero step and a zero
/// gradient change, `curvature` for negative and relatively small curvature, and `nonfinite` for an
/// overflowing curvature. Tolerances: matrix entries `1e-12 * max(1, |b|)`; `curvature` and
/// `curvature_threshold` relative `1e-12`, nonfinite tags exactly; `applied` and `skip_reason` exactly.
/// `bfgs_inverse_update` returns the same matrix and flag bit for bit. A native case adds an update whose
/// arithmetic overflows (`s = (1e150, 0)`, `y = (1e-160, 0)`): it is `nonfinite` and keeps its terms.
///
/// Regression: a skipped update without a truthful reason, terms that differ from DesignOptPy, terms for a
/// skip before the update arithmetic, or a changed matrix or flag of the plain update.
#[test]
fn bfgs_inverse_update_record_matches_reference_vectors() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G078-bfgs-inverse-update-record.json");
    let text = std::fs::read_to_string(&path).expect("reference vector file");
    let document: Value = serde_json::from_str(&text).expect("strict JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let inverse = matrix(&case["inverse_hessian"]);
        let step = vector(&case["step"]);
        let change = vector(&case["gradient_change"]);
        let tolerance = number(&case["curvature_tolerance"]);
        let include_terms = case["include_terms"].as_bool().expect("include_terms");
        let (updated, record) = bfgs_inverse_update_with_record(
            &inverse,
            step.view(),
            change.view(),
            tolerance,
            include_terms,
        )?;
        let expected = &case["expected"];
        assert_matrix_close(&updated, &matrix(&expected["matrix"]), name);
        assert_eq!(
            record.applied,
            expected["applied"].as_bool().expect("applied"),
            "{name}"
        );
        let reason = expected["skip_reason"]
            .as_str()
            .map(|text| BfgsSkipReason::from_name(text).expect("known reason"));
        assert_eq!(record.skip_reason, reason, "{name}");
        assert_eq!(
            record.skip_reason.map(BfgsSkipReason::as_str),
            expected["skip_reason"].as_str()
        );
        assert_close(record.curvature, number(&expected["curvature"]), name);
        assert_close(
            record.curvature_threshold,
            number(&expected["curvature_threshold"]),
            name,
        );
        for (term, key) in [
            (&record.first_term, "first_term"),
            (&record.second_term, "second_term"),
            (&record.third_term, "third_term"),
        ] {
            match term {
                Some(term) => assert_matrix_close(term, &matrix(&expected[key]), name),
                None => assert!(expected[key].is_null(), "{name}: {key} missing"),
            }
        }
        let (plain, applied) =
            bfgs_inverse_update(&inverse, step.view(), change.view(), tolerance)?;
        assert_eq!(plain, updated, "{name}");
        assert_eq!(applied, record.applied, "{name}");
    }
    let (unchanged, record) = bfgs_inverse_update_with_record(
        &Array2::eye(2),
        array![1e150, 0.0].view(),
        array![1e-160, 0.0].view(),
        1e-12,
        true,
    )?;
    assert_eq!(unchanged, Array2::<f64>::eye(2));
    assert_eq!(record.skip_reason, Some(BfgsSkipReason::Nonfinite));
    assert!(
        record.first_term.is_some() && record.second_term.is_some() && record.third_term.is_some()
    );
    Ok(())
}
