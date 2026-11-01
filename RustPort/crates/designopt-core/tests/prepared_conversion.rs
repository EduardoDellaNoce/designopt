//! Prepared conversion preserves requirement arithmetic while reusing independent checked settings.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{
    DeficitConversion, DeficitConversionPolicy, DesignEvaluator, DesignOptError,
    MappedDesignEvaluator, MappingResponse, PreparedDeficitConversion, measure_to_deficit,
};
use ndarray::{Array1, Array2, ArrayView2, array};

/// Two-sided scalar limits accept any width when both side weights override an unused shared vector.
/// Analytic deficits use a span of ten, lower weight two, and upper weight four.
#[test]
fn effective_side_weights_preserve_analytic_deficits_without_an_unused_width() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![0.0]),
        upper_limit: Some(array![10.0]),
        weight: Some(array![3.0, 4.0, 5.0]),
        weight_lower_limit: Some(array![2.0]),
        weight_upper_limit: Some(array![4.0]),
        ..Default::default()
    };
    let prepared = PreparedDeficitConversion::new(&policy).unwrap();
    let result: DeficitConversion = prepared
        .convert(array![[-5.0], [5.0], [15.0]].view())
        .unwrap();
    assert_eq!(result, (array![[1.0], [-0.125], [2.0]], array![10.0]));
    assert_eq!(
        measure_to_deficit(array![[-5.0], [5.0], [15.0]].view(), &policy).unwrap(),
        result
    );
    assert_eq!(
        prepared.convert(array![[5.0, 15.0]].view()).unwrap(),
        (array![[-0.125, 2.0]], array![10.0, 10.0])
    );
}

/// Policy writes affect standalone conversion but cannot alter an earlier prepared conversion.
/// Returned factors are also independent, so editing them cannot change later normalization.
#[test]
fn prepared_settings_and_returned_factors_are_independent_of_caller_writes() {
    let mut policy = DeficitConversionPolicy {
        normalization_factor: Some(array![1.0]),
        weight: Some(array![2.0]),
        ..Default::default()
    };
    let prepared = PreparedDeficitConversion::new(&policy).unwrap();
    let mut first = prepared.convert(array![[1.0]].view()).unwrap();
    first.0[(0, 0)] = -99.0;
    first.1[0] = 99.0;
    policy.upper_limit = Some(array![-1.0]);
    policy.weight.as_mut().unwrap()[0] = 3.0;
    assert_eq!(
        prepared.convert(array![[1.0]].view()).unwrap(),
        (array![[2.0]], array![1.0])
    );
    assert_eq!(
        measure_to_deficit(array![[1.0]].view(), &policy).unwrap(),
        (array![[6.0]], array![1.0])
    );
}

/// Scalar policies preserve empty shapes. Used vectors require the same width even without sample rows.
#[test]
fn scalar_and_vector_conversions_preserve_empty_shapes_and_check_widths() {
    let scalar = PreparedDeficitConversion::new(&DeficitConversionPolicy::default()).unwrap();
    for rows in [0, 2] {
        for columns in [0, 1, 3] {
            let result = scalar
                .convert(Array2::from_elem((rows, columns), 1.0).view())
                .unwrap();
            assert_eq!(result.0, Array2::from_elem((rows, columns), 1.0));
            assert_eq!(result.1, Array1::<f64>::ones(columns));
        }
    }
    let vector = PreparedDeficitConversion::new(&DeficitConversionPolicy {
        upper_limit: Some(array![1.0, 2.0]),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        vector
            .convert(Array2::zeros((0, 2)).view())
            .unwrap()
            .0
            .dim(),
        (0, 2)
    );
    assert!(vector.convert(Array2::zeros((0, 1)).view()).is_err());
    let empty = PreparedDeficitConversion::new(&DeficitConversionPolicy {
        upper_limit: Some(Array1::zeros(0)),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        empty.convert(Array2::zeros((3, 0)).view()).unwrap().0.dim(),
        (3, 0)
    );
    assert!(empty.convert(Array2::zeros((0, 1)).view()).is_err());
    assert!(scalar.convert(array![[f64::NAN]].view()).is_err());
}

/// Each batch resolves its own observed normalization. Earlier batches never become an implicit reference scale.
#[test]
fn observed_automatic_factors_are_recomputed_for_each_prepared_and_standalone_batch() {
    let policy = DeficitConversionPolicy {
        upper_limit: Some(array![f64::INFINITY]),
        normalize_with_measure: true,
        ..Default::default()
    };
    let prepared = PreparedDeficitConversion::new(&policy).unwrap();
    for (samples, expected) in [
        (array![[2.0], [6.0]], 4.0),
        (array![[3.0], [9.0]], 6.0),
        (array![[2.0], [6.0]], 4.0),
        (Array2::zeros((0, 1)), 1.0),
    ] {
        assert_eq!(
            prepared.convert(samples.view()).unwrap().1,
            array![expected]
        );
        assert_eq!(
            measure_to_deficit(samples.view(), &policy).unwrap().1,
            array![expected]
        );
    }
}

/// Preparation rejects invalid settings before a mapped model can run, including an overridden invalid shared weight.
#[test]
fn invalid_prepared_settings_fail_before_any_mapping_work() {
    let policies = [
        DeficitConversionPolicy {
            lower_limit: Some(array![f64::INFINITY]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            upper_limit: Some(array![f64::NEG_INFINITY]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            lower_limit: Some(array![2.0]),
            upper_limit: Some(array![1.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            lower_limit: Some(array![2.0]),
            upper_limit: Some(array![1.0]),
            normalization_factor: Some(Array1::zeros(0)),
            ..Default::default()
        },
        DeficitConversionPolicy {
            normalization_factor: Some(array![0.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            normalization_factor: Some(array![f64::INFINITY]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            weight: Some(array![f64::NAN, 1.0]),
            weight_lower_limit: Some(array![1.0]),
            weight_upper_limit: Some(array![1.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            lower_limit: Some(array![0.0, 0.0]),
            upper_limit: Some(array![1.0, 2.0, 3.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            weight_lower_limit: Some(array![0.0]),
            weight_upper_limit: Some(Array1::zeros(0)),
            ..Default::default()
        },
    ];
    for policy in policies {
        assert!(PreparedDeficitConversion::new(&policy).is_err());
        let calls = Cell::new(0);
        let model = |samples: ArrayView2<'_, f64>| {
            calls.set(calls.get() + 1);
            MappingResponse::new(samples.to_owned(), Array2::zeros((samples.nrows(), 0)))
        };
        assert!(
            MappedDesignEvaluator::new(model, DeficitConversionPolicy::default(), policy).is_err()
        );
        assert_eq!(calls.get(), 0);
    }
}

/// Large finite differences retain a representable result. Positive deficits cannot silently underflow into satisfaction.
#[test]
fn prepared_arithmetic_retains_overflow_recovery_and_explicit_numerical_failures() {
    let large = PreparedDeficitConversion::new(&DeficitConversionPolicy {
        lower_limit: Some(array![-1e308]),
        upper_limit: Some(array![f64::INFINITY]),
        normalization_factor: Some(array![1e308]),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        large.convert(array![[1e308]].view()).unwrap().0,
        array![[-2.0]]
    );
    for (response, factor, weight) in [
        (f64::from_bits(1), 2.0, 1.0),
        (1e-200, 1.0, 1e-200),
        (1e308, 1e-308, 1.0),
    ] {
        let prepared = PreparedDeficitConversion::new(&DeficitConversionPolicy {
            normalization_factor: Some(array![factor]),
            weight: Some(array![weight]),
            ..Default::default()
        })
        .unwrap();
        assert!(matches!(
            prepared.convert(array![[response]].view()),
            Err(DesignOptError::Numerical(_))
        ));
    }
}

/// Repeated mapped evaluations keep explicit rejection in lower-only and inactive columns, and retain successful work counts.
#[test]
fn prepared_mapping_reuse_preserves_rejection_and_diagnostics() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![0.0, f64::NEG_INFINITY]),
        upper_limit: Some(array![f64::INFINITY]),
        normalization_factor: Some(array![1.0]),
        ..Default::default()
    };
    let model = |samples: ArrayView2<'_, f64>| {
        let response = Array2::from_shape_fn((samples.nrows(), 2), |(row, _)| {
            if samples[(row, 0)] == 0.0 {
                f64::INFINITY
            } else {
                2.0
            }
        });
        MappingResponse::new(response.clone(), response)
    };
    let mut evaluator = MappedDesignEvaluator::new(model, policy.clone(), policy).unwrap();
    evaluator.set_diagnostics(true);
    let expected = array![[f64::INFINITY, f64::INFINITY], [-2.0, f64::NEG_INFINITY]];
    for _ in 0..2 {
        let result = evaluator.evaluate(array![[0.0], [1.0]].view()).unwrap();
        assert_eq!(result.performance_deficit(), &expected);
        assert_eq!(result.physical_feasibility_deficit(), &expected);
    }
    let diagnostics = evaluator.diagnostics().unwrap();
    assert_eq!(diagnostics.evaluations, 2);
    assert_eq!(diagnostics.samples, 4);
    assert_eq!(
        diagnostics
            .last_response
            .as_ref()
            .unwrap()
            .performance_measure()
            .dim(),
        (2, 2)
    );
}
