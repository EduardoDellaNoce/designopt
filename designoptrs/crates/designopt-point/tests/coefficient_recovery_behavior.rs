//! Check bounded coefficient recovery, stable callback schemas, and independent sampled consistency evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::coefficients::{
    CoefficientProbeOptions, FunctionEvaluation, QuadraticCoefficients,
    extract_affine_coefficients, extract_quadratic_coefficients, validate_affine_coefficients,
    validate_quadratic_coefficients,
};
use designopt_point::programming::ProgramBounds;
use ndarray::{Array2, Array3, ArrayView2, array};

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
        assert_eq!(quadratic.models[0].quadratic, Array3::zeros((2, 1, 1)));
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
        assert_eq!(quadratic.models[0].quadratic, Array3::zeros((1, 1, 1)));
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
