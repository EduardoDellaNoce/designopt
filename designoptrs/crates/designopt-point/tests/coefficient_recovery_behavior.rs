//! Check bounded coefficient recovery, its reported probe domain and row cap, stable callback schemas,
//! and independent sampled consistency evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::Cell, path::Path};

use designopt_core::{DesignOptError, Result};
use designopt_point::coefficients::{
    CoefficientProbeOptions, CoefficientRecoveryEvidence, FunctionEvaluation,
    QuadraticCoefficients, extract_affine_coefficients, extract_quadratic_coefficients,
    validate_affine_coefficients, validate_quadratic_coefficients,
};
use designopt_point::programming::ProgramBounds;
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, array};
use serde_json::Value;

/// Recover multiple affine columns and an empty group without exceeding the physical callback domain or row cap.
#[test]
fn bounded_affine_groups_keep_original_units_and_observed_work() {
    let mut observed = 0;
    let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        assert_eq!(points.nrows(), 1);
        assert!((2.0..=3.0).contains(&points[(0, 0)]));
        assert!((4.0..=6.0).contains(&points[(0, 1)]));
        observed += points.nrows();
        let mut evaluation =
            FunctionEvaluation::single(Array2::from_shape_fn((points.nrows(), 2), |(i, o)| {
                if o == 0 {
                    2.0 * points[(i, 0)] - 3.0 * points[(i, 1)] + 7.0
                } else {
                    -points[(i, 0)] + 4.0 * points[(i, 1)] + 6.0
                }
            }));
        evaluation.values.push(Array2::zeros((points.nrows(), 0)));
        evaluation.metadata.insert("route".into(), "affine".into());
        Ok(evaluation)
    };
    let options = CoefficientProbeOptions {
        bounds: Some(ProgramBounds::new(array![2.0, 4.0], array![3.0, 6.0]).unwrap()),
        batch_size: 1,
        ..Default::default()
    };
    let recovery = extract_affine_coefficients(Some(&mut callback), 2, &options).unwrap();
    assert_eq!(recovery.models.len(), 2);
    assert_eq!(recovery.models[0].linear, array![[2.0, -3.0], [-1.0, 4.0]]);
    assert_eq!(recovery.models[0].constant, array![7.0, 6.0]);
    assert_eq!(recovery.models[1].linear.dim(), (0, 2));
    assert_eq!(recovery.evidence.counts.rows, 3);
    assert_eq!(recovery.evidence.counts.batches, 3);
    let samples = recovery.evidence.evaluation.as_ref().unwrap();
    assert_eq!(samples.batch_metadata[0]["route"], "affine");
    let validation =
        validate_affine_coefficients(&mut callback, &recovery.models, &options, 1e-10).unwrap();
    assert!(validation.passed, "{validation:?}");
    assert_eq!(validation.counts.rows, 4);
    assert_eq!(validation.counts.batches, 4);
    assert_eq!(
        observed,
        recovery.evidence.counts.rows + validation.counts.rows
    );
    assert_ne!(validation.evaluation.unwrap().points, samples.points);
}

/// Recover quadratic cross terms while keeping a fixed coordinate unchanged and absorbing its value into the constant.
#[test]
fn quadratic_cross_terms_and_fixed_coordinates_keep_the_restricted_model() {
    let options = CoefficientProbeOptions {
        bounds: Some(ProgramBounds::new(array![2.0, 4.0, 7.0], array![3.0, 6.0, 7.0]).unwrap()),
        batch_size: 2,
        retain_probes: false,
        ..Default::default()
    };
    let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        assert!(points.nrows() <= 2);
        assert!(points.column(2).iter().all(|&x| x == 7.0));
        Ok(FunctionEvaluation::single(Array2::from_shape_fn(
            (points.nrows(), 1),
            |(i, _)| {
                let (x, y) = (points[(i, 0)], points[(i, 1)]);
                x * x + 2.0 * x * y + 3.0 * y * y + 4.0 * x - 5.0 * y + 6.0 + 2.0 * points[(i, 2)]
            },
        )))
    };
    let recovery = extract_quadratic_coefficients(Some(&mut callback), 3, &options).unwrap();
    let model = &recovery.models[0];
    assert_eq!(model.linear, array![[4.0, -5.0, 0.0]]);
    assert_eq!(model.constant, array![20.0]);
    assert_eq!(
        model.quadratic.index_axis(ndarray::Axis(0), 0),
        array![[1.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 0.0]]
    );
    assert_eq!(recovery.evidence.counts.rows, 6);
    assert!(recovery.evidence.evaluation.is_none());
    let validation =
        validate_quadratic_coefficients(&mut callback, &recovery.models, &options, 1e-10).unwrap();
    assert!(validation.passed, "{validation:?}");
    assert!(validation.evaluation.is_none());
    assert!(validation.predictions.is_none());
}

/// Reject invalid physical controls before calling a user callback, including a step that cannot change its center.
#[test]
fn invalid_probe_geometry_never_calls_the_model() {
    let mut calls = 0;
    let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        calls += 1;
        Ok(FunctionEvaluation::single(Array2::zeros((
            points.nrows(),
            1,
        ))))
    };
    for options in [
        CoefficientProbeOptions {
            batch_size: 0,
            ..Default::default()
        },
        CoefficientProbeOptions {
            center: Some(array![1e20]),
            scale: Some(array![1.0]),
            ..Default::default()
        },
        CoefficientProbeOptions {
            bounds: Some(ProgramBounds::new(array![10.0], array![20.0]).unwrap()),
            center: Some(array![15.0]),
            scale: Some(array![6.0]),
            ..Default::default()
        },
        CoefficientProbeOptions {
            scale: Some(array![-1.0]),
            ..Default::default()
        },
        CoefficientProbeOptions {
            center: Some(array![1e16]),
            scale: Some(array![3.0]),
            ..Default::default()
        },
        CoefficientProbeOptions {
            bounds: Some(ProgramBounds::new(array![0.0], array![1.0]).unwrap()),
            center: Some(array![0.0]),
            ..Default::default()
        },
    ] {
        assert!(extract_affine_coefficients(Some(&mut callback), 1, &options).is_err());
        assert!(extract_quadratic_coefficients(Some(&mut callback), 1, &options).is_err());
    }
    assert_eq!(calls, 0);
}

/// Keep finite constant models and identify unresolved columns independently from resolved outputs.
#[test]
fn large_constants_return_models_with_per_output_resolution_evidence() {
    for constant in [1e20, 1e308] {
        let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(Array2::from_shape_fn(
                (points.nrows(), 2),
                |(i, j)| {
                    if j == 0 { constant } else { points[(i, 0)] }
                },
            )))
        };
        let affine = extract_affine_coefficients(
            Some(&mut callback),
            1,
            &CoefficientProbeOptions::default(),
        )
        .unwrap();
        assert_eq!(affine.evidence.unresolved_outputs, vec![vec![0]]);
        assert_eq!(affine.models[0].constant, array![constant, 0.0]);
        assert_eq!(affine.models[0].linear, array![[0.0], [1.0]]);
        let quadratic = extract_quadratic_coefficients(
            Some(&mut callback),
            1,
            &CoefficientProbeOptions::default(),
        )
        .unwrap();
        assert_eq!(quadratic.evidence.unresolved_outputs, vec![vec![0]]);
        assert_eq!(quadratic.models[0].constant, array![constant, 0.0]);
        assert_eq!(
            quadratic.models[0].quadratic,
            Array3::<f64>::zeros((2, 1, 1))
        );
    }
}

/// Independent validation observes a center and the new fourth design, rather than only the old three roots.
#[test]
fn validation_exposes_a_polynomial_hidden_at_the_old_designs() {
    let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        Ok(FunctionEvaluation::single(points.mapv(|x| {
            x * (x - 1.0) * (x + 0.73) * (x - 0.4893) * (x + 0.6461)
        })))
    };
    let options = CoefficientProbeOptions::default();
    let recovery = extract_affine_coefficients(Some(&mut callback), 1, &options).unwrap();
    let validation =
        validate_affine_coefficients(&mut callback, &recovery.models, &options, 1e-8).unwrap();
    assert!(!validation.passed);
    assert_eq!(validation.counts.rows, 4);
}

/// Reject group-count and width changes even when every callback value is individually finite.
#[test]
fn coefficient_batches_require_stable_group_counts_and_widths() {
    for change_group_count in [false, true] {
        let mut calls = 0;
        let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            calls += 1;
            let width = if !change_group_count && calls == 2 {
                2
            } else {
                1
            };
            let mut evaluation = FunctionEvaluation::single(Array2::zeros((points.nrows(), width)));
            if change_group_count && calls == 2 {
                evaluation.values.push(Array2::zeros((points.nrows(), 0)));
            }
            Ok(evaluation)
        };
        let options = CoefficientProbeOptions {
            batch_size: 1,
            ..Default::default()
        };
        assert!(extract_affine_coefficients(Some(&mut callback), 1, &options).is_err());
    }
}

/// Return typed empty models and zero callback work when a low-level callback is absent.
#[test]
fn absent_callbacks_return_empty_typed_models() {
    let affine = extract_affine_coefficients(None, 2, &CoefficientProbeOptions::default()).unwrap();
    let quadratic =
        extract_quadratic_coefficients(None, 2, &CoefficientProbeOptions::default()).unwrap();
    assert_eq!(affine.models[0].linear.dim(), (0, 2));
    assert_eq!(quadratic.models[0].quadratic.dim(), (0, 2, 2));
    assert_eq!(affine.evidence.counts.rows, 0);
    assert_eq!(quadratic.evidence.counts.batches, 0);
}

/// Default geometry must use bounded represented probes on ordinary and movable subnormal intervals.
#[test]
fn default_geometry_recovers_identity_on_rounded_and_subnormal_intervals() {
    let tiny = f64::from_bits(1);
    for (lower, upper) in [(1.0, 1.3), (tiny, 3.0 * tiny)] {
        let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            assert!(points.iter().all(|&x| x >= lower && x <= upper));
            Ok(FunctionEvaluation::single(points.to_owned()))
        };
        let options = CoefficientProbeOptions {
            bounds: Some(ProgramBounds::new(array![lower], array![upper]).unwrap()),
            ..Default::default()
        };
        let affine = extract_affine_coefficients(Some(&mut callback), 1, &options).unwrap();
        assert_eq!(affine.models[0].linear, array![[1.0]]);
        assert_eq!(affine.models[0].constant, array![0.0]);
        assert!(
            validate_affine_coefficients(&mut callback, &affine.models, &options, 0.0)
                .unwrap()
                .passed
        );
        let quadratic = extract_quadratic_coefficients(Some(&mut callback), 1, &options).unwrap();
        assert_eq!(
            quadratic.models[0].quadratic,
            Array3::<f64>::zeros((1, 1, 1))
        );
        assert_eq!(quadratic.models[0].linear, array![[1.0]]);
        assert_eq!(quadratic.models[0].constant, array![0.0]);
    }
}

/// Coordinate order must not erase a representable mixed coefficient through an underflowing intermediate quotient.
#[test]
fn mixed_recovery_preserves_representable_coefficients_in_both_coordinate_orders() {
    let huge = 2.0_f64.powi(600);
    let small = 2.0_f64.powi(-600);
    for scale in [array![huge, small], array![small, huge]] {
        let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(Array2::from_shape_fn(
                (points.nrows(), 1),
                |(i, _)| (points[(i, 0)] * points[(i, 1)]) * small,
            )))
        };
        let options = CoefficientProbeOptions {
            center: Some(array![0.0, 0.0]),
            scale: Some(scale.clone()),
            ..Default::default()
        };
        let recovered = extract_quadratic_coefficients(Some(&mut callback), 2, &options).unwrap();
        let model = &recovered.models[0];
        assert_eq!(model.quadratic[(0, 0, 1)], small / 2.0);
        assert_eq!(model.quadratic[(0, 1, 0)], small / 2.0);
        assert_eq!(
            model.evaluate(array![[scale[0], scale[1]]].view()).unwrap(),
            array![[small]]
        );
        assert!(
            validate_quadratic_coefficients(&mut callback, &recovered.models, &options, 1e-14)
                .unwrap()
                .passed
        );
    }
}

/// Public quadratic evaluation must retain both complete symmetric mixed products despite severe physical scaling.
#[test]
fn quadratic_evaluation_keeps_both_representable_symmetric_products() {
    let huge = 2.0_f64.powi(600);
    let small = 2.0_f64.powi(-600);
    let mut quadratic = Array3::zeros((1, 2, 2));
    quadratic[(0, 0, 1)] = small / 2.0;
    quadratic[(0, 1, 0)] = small / 2.0;
    let model = QuadraticCoefficients {
        quadratic,
        linear: array![[0.0, 0.0]],
        constant: array![0.0],
    };
    assert_eq!(
        model
            .evaluate(array![[small, huge], [huge, small]].view())
            .unwrap(),
        array![[small], [small]]
    );
}

/// A nonzero complete product outside the representable range must fail instead of silently disappearing.
#[test]
fn unrepresentable_nonzero_quadratic_products_return_numerical_errors() {
    let model = QuadraticCoefficients {
        quadratic: Array3::from_elem((1, 1, 1), 1.0),
        linear: array![[0.0]],
        constant: array![0.0],
    };
    assert!(matches!(
        model.evaluate(array![[2.0_f64.powi(-600)]].view()),
        Err(designopt_core::DesignOptError::Numerical(_))
    ));
}

/// Recover the affine model of `3 x0 + 2 x1 + 7`, or the quadratic model of `x0^2 + x0 x1 + x1^2`, in two variables.
///
/// Inputs: the model kind and the probe options. Output: the recovery evidence and every coefficient of the one
/// model in one flat list (quadratic terms first, then linear terms and the constant), so that two recoveries can
/// be compared exactly. The callback asserts that it receives two columns.
fn recover_two_variable_fixture(
    quadratic: bool,
    options: &CoefficientProbeOptions,
) -> (CoefficientRecoveryEvidence, Vec<f64>) {
    let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        assert_eq!(points.ncols(), 2);
        Ok(FunctionEvaluation::single(Array2::from_shape_fn(
            (points.nrows(), 1),
            |(i, _)| {
                let (x, y) = (points[(i, 0)], points[(i, 1)]);
                if quadratic {
                    x * x + x * y + y * y
                } else {
                    3.0 * x + 2.0 * y + 7.0
                }
            },
        )))
    };
    if quadratic {
        let recovery = extract_quadratic_coefficients(Some(&mut callback), 2, options).unwrap();
        let model = &recovery.models[0];
        let coefficients = model
            .quadratic
            .iter()
            .chain(model.linear.iter())
            .chain(model.constant.iter())
            .copied()
            .collect();
        (recovery.evidence, coefficients)
    } else {
        let recovery = extract_affine_coefficients(Some(&mut callback), 2, options).unwrap();
        let model = &recovery.models[0];
        let coefficients = model
            .linear
            .iter()
            .chain(model.constant.iter())
            .copied()
            .collect();
        (recovery.evidence, coefficients)
    }
}

/// Recovery evidence reports the declared probe domain, and that geometry reproduces the probes of the recovery.
///
/// Probe bounds `[2, 0]` to `[2, 4]` give `bounds.lower == [2, 0]` and `bounds.upper == [2, 4]`. No probe bounds
/// give negative and positive infinity. For both domains and both extractors, every retained probe row lies inside
/// the reported bounds. A second recovery with the reported bounds, center, and scale submits the same probe rows
/// and returns the same coefficients; the comparison is exact. An absent callback with `max_evaluations: Some(0)`
/// returns `Ok`, does no callback work, and reports the same domain, because it returns before the row-cap check.
///
/// Regression: the evidence omits the declared domain, so callers cannot place independent designs in it, or an
/// absent callback fails the cap check, or the reported geometry does not reproduce the probes that the callback
/// received.
#[test]
fn recovery_evidence_reports_the_declared_probe_domain() {
    let bounded = ProgramBounds::new(array![2.0, 0.0], array![2.0, 4.0]).unwrap();
    for (probe_bounds, lower, upper) in [
        (Some(bounded), array![2.0, 0.0], array![2.0, 4.0]),
        (
            None,
            Array1::from_elem(2, f64::NEG_INFINITY),
            Array1::from_elem(2, f64::INFINITY),
        ),
    ] {
        let options = CoefficientProbeOptions {
            bounds: probe_bounds.clone(),
            ..Default::default()
        };
        for quadratic in [false, true] {
            let (evidence, coefficients) = recover_two_variable_fixture(quadratic, &options);
            assert_eq!(evidence.bounds.lower, lower);
            assert_eq!(evidence.bounds.upper, upper);
            let points = &evidence.evaluation.as_ref().unwrap().points;
            for row in points.rows() {
                for j in 0..2 {
                    assert!((lower[j]..=upper[j]).contains(&row[j]), "{row}");
                }
            }
            let replay = CoefficientProbeOptions {
                bounds: Some(evidence.bounds.clone()),
                center: Some(evidence.center.clone()),
                scale: Some(evidence.scale.clone()),
                ..Default::default()
            };
            let (repeated, repeated_coefficients) =
                recover_two_variable_fixture(quadratic, &replay);
            assert_eq!(repeated.evaluation.unwrap().points, *points);
            assert_eq!(repeated_coefficients, coefficients);
        }
        let absent = CoefficientProbeOptions {
            bounds: probe_bounds,
            max_evaluations: Some(0),
            ..Default::default()
        };
        let affine = extract_affine_coefficients(None, 2, &absent).unwrap();
        let quadratic = extract_quadratic_coefficients(None, 2, &absent).unwrap();
        for evidence in [&affine.evidence, &quadratic.evidence] {
            assert_eq!(evidence.bounds.lower, lower);
            assert_eq!(evidence.bounds.upper, upper);
            assert_eq!(evidence.counts.rows, 0);
        }
    }
}

/// Read the `cases` list of one reference vector file in `tests/data/reference-vectors`.
///
/// Input: the file name. Output: the nonempty list of case records. The function panics when the file is missing,
/// is not strict JSON, or holds no case.
fn reference_cases(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file");
    let document: Value = serde_json::from_str(&text).expect("strict JSON");
    let cases = document["cases"].as_array().expect("cases").clone();
    assert!(!cases.is_empty());
    cases
}

/// Decode one reference value: a JSON number, or the tag `{"state": "nonfinite", "value": NAME}`.
///
/// The names are `negative_infinity`, `positive_infinity`, and `nan`. Any other value panics.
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

/// Decode a JSON list of reference values as an owned vector.
fn reference_vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(reference_value)
        .collect()
}

/// Build probe options from the `options` record of a case. Each of `bounds`, `center`, and `scale` is optional.
///
/// `bounds` holds `lower` and `upper` lists with nonfinite tags for absent bounds. The other fields keep their defaults.
fn reference_options(case: &Value) -> CoefficientProbeOptions {
    let options = &case["options"];
    let optional_vector =
        |key: &str| (!options[key].is_null()).then(|| reference_vector(&options[key]));
    CoefficientProbeOptions {
        bounds: (!options["bounds"].is_null()).then(|| {
            ProgramBounds::new(
                reference_vector(&options["bounds"]["lower"]),
                reference_vector(&options["bounds"]["upper"]),
            )
            .unwrap()
        }),
        center: optional_vector("center"),
        scale: optional_vector("scale"),
        ..Default::default()
    }
}

/// The resolved geometry and the probe rows of both extractors equal the DesignOptPy reference vectors.
///
/// The cases come from `tests/data/reference-vectors/G180-probe-geometry.json`, which DesignOptPy wrote. Each case
/// runs `extract_affine_coefficients` and `extract_quadratic_coefficients` with the callback `sum(x)`. The test
/// compares `center`, `scale`, `free_coordinates`, and `bounds` (with infinities for absent bounds), and
/// `counts.rows` with the affine and quadratic probe rows. All inputs are dyadic, so the comparison is exact.
///
/// Regression: the native geometry or probe count diverges from DesignOptPy.
#[test]
fn probe_geometry_matches_the_reference_vectors() {
    for case in reference_cases("G180-probe-geometry.json") {
        let name = case["name"].as_str().expect("case name");
        let dimension = usize::try_from(case["n_dimension"].as_u64().unwrap()).unwrap();
        let options = reference_options(&case);
        let expected = &case["expected"];
        let free: Vec<usize> = expected["free_coordinates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| usize::try_from(index.as_u64().unwrap()).unwrap())
            .collect();
        let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(
                points.sum_axis(Axis(1)).insert_axis(Axis(1)),
            ))
        };
        let affine = extract_affine_coefficients(Some(&mut callback), dimension, &options).unwrap();
        let quadratic =
            extract_quadratic_coefficients(Some(&mut callback), dimension, &options).unwrap();
        for (evidence, rows) in [
            (&affine.evidence, "affine_probe_rows"),
            (&quadratic.evidence, "quadratic_probe_rows"),
        ] {
            assert_eq!(
                evidence.center,
                reference_vector(&expected["center"]),
                "{name}"
            );
            assert_eq!(
                evidence.scale,
                reference_vector(&expected["scale"]),
                "{name}"
            );
            assert_eq!(evidence.free_coordinates, free, "{name}");
            assert_eq!(
                evidence.bounds.lower,
                reference_vector(&expected["bounds"]["lower"]),
                "{name}"
            );
            assert_eq!(
                evidence.bounds.upper,
                reference_vector(&expected["bounds"]["upper"]),
                "{name}"
            );
            assert_eq!(
                evidence.counts.rows,
                usize::try_from(expected[rows].as_u64().unwrap()).unwrap(),
                "{name}: {rows}"
            );
        }
    }
}

/// The row cap accepts or rejects each recovery and validation case of the DesignOptPy reference vectors.
///
/// The cases come from `tests/data/reference-vectors/G180-max-evaluations.json`. Every case uses `batch_size: 2`
/// and a callback that returns one group with two affine columns; the vector files hold no batch size, and the
/// required rows do not depend on it. Recovery routes call the extractor with the cap. The `validation` route
/// recovers an affine model without a cap, then calls `validate_affine_coefficients` with the cap. A rejected case
/// returns `InvalidInput` with the exact message, and the callback receives no row during that operation.
/// An accepted case reports `counts.rows == required_rows`, and the callback receives exactly those rows.
/// The comparison of counts and messages is exact.
///
/// Regression: the cap counts the wrong rows (fixed coordinates, batches, or output columns), uses another
/// message, or rejects after a callback.
#[test]
fn max_evaluations_matches_the_reference_vectors() {
    for case in reference_cases("G180-max-evaluations.json") {
        let name = case["name"].as_str().expect("case name");
        let dimension = usize::try_from(case["n_dimension"].as_u64().unwrap()).unwrap();
        let required = usize::try_from(case["required_rows"].as_u64().unwrap()).unwrap();
        let accepted = case["accepted"].as_bool().unwrap();
        let message = case["message"].as_str();
        let capped = CoefficientProbeOptions {
            batch_size: 2,
            max_evaluations: case["max_evaluations"]
                .as_u64()
                .map(|cap| usize::try_from(cap).unwrap()),
            ..reference_options(&case)
        };
        let rows = Cell::new(0);
        let mut callback = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            rows.set(rows.get() + points.nrows());
            Ok(FunctionEvaluation::single(Array2::from_shape_fn(
                (points.nrows(), 2),
                |(i, o)| {
                    let row = points.row(i);
                    if o == 0 {
                        row.sum()
                    } else {
                        row.iter()
                            .enumerate()
                            .map(|(j, x)| (j as f64 + 2.0) * x)
                            .sum::<f64>()
                            - 1.0
                    }
                },
            )))
        };
        let outcome = match case["route"].as_str() {
            Some("affine-recovery") => {
                extract_affine_coefficients(Some(&mut callback), dimension, &capped)
                    .map(|recovery| recovery.evidence.counts.rows)
            }
            Some("quadratic-recovery") => {
                extract_quadratic_coefficients(Some(&mut callback), dimension, &capped)
                    .map(|recovery| recovery.evidence.counts.rows)
            }
            Some("validation") => {
                let uncapped = CoefficientProbeOptions {
                    max_evaluations: None,
                    ..capped.clone()
                };
                let recovery =
                    extract_affine_coefficients(Some(&mut callback), dimension, &uncapped).unwrap();
                rows.set(0);
                validate_affine_coefficients(&mut callback, &recovery.models, &capped, 1e-10)
                    .map(|validation| validation.counts.rows)
            }
            other => panic!("{name}: unknown route {other:?}"),
        };
        match (accepted, outcome) {
            (true, Ok(counted)) => {
                assert!(message.is_none(), "{name}");
                assert_eq!(counted, required, "{name}");
                assert_eq!(rows.get(), required, "{name}");
            }
            (false, Err(DesignOptError::InvalidInput(text))) => {
                assert_eq!(Some(text.as_str()), message, "{name}");
                assert_eq!(rows.get(), 0, "{name}");
            }
            (_, other) => panic!("{name}: unexpected outcome {other:?}"),
        }
    }
}
