//! Prediction groups reuse checked requirement settings without changing trusted-row evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DeficitConversionPolicy, DesignEvaluator};
use designopt_sso::evaluation::{FastForwardEvaluator, PredictionGroup, PredictionRange};
use ndarray::{Array1, Array2, ArrayView2, array};

/// Effective side weights determine response width. Repeated predictions keep analytic deficits and exclude untrusted designs.
#[test]
fn prepared_prediction_reuse_ignores_overridden_weight_width_and_preserves_trust() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![0.0]),
        upper_limit: Some(array![10.0, 20.0]),
        weight: Some(array![3.0, 4.0, 5.0]),
        weight_lower_limit: Some(array![2.0]),
        weight_upper_limit: Some(array![4.0]),
        ..Default::default()
    };
    let group = PredictionGroup::new(
        |samples: ArrayView2<'_, f64>| {
            assert!(samples.iter().all(|value| (0.0..=1.0).contains(value)));
            Ok(Array2::from_shape_fn(
                (samples.nrows(), 2),
                |(_, column)| {
                    if column == 0 { 5.0 } else { 30.0 }
                },
            ))
        },
        policy,
        PredictionRange::from_bounds(array![0.0], array![1.0]).unwrap(),
    )
    .unwrap();
    let mut evaluator = FastForwardEvaluator::new(
        group,
        PredictionGroup::default_deficit(array![-3.0]).unwrap(),
    );
    evaluator.set_diagnostics(true);
    for _ in 0..2 {
        let result = evaluator.evaluate(array![[0.5], [2.0]].view()).unwrap();
        assert_eq!(
            result.performance_deficit(),
            &array![[-0.125, 2.0], [f64::INFINITY, f64::INFINITY]]
        );
        assert_eq!(
            result.physical_feasibility_deficit(),
            &array![[-3.0], [-3.0]]
        );
        let diagnostics = evaluator.diagnostics().unwrap();
        assert_eq!(
            diagnostics.performance_measure,
            array![[5.0, 30.0], [f64::INFINITY, f64::INFINITY]]
        );
        assert_eq!(
            diagnostics.performance_prediction_range_valid,
            Some(array![true, false])
        );
    }
    let empty = evaluator.evaluate(Array2::zeros((0, 1)).view()).unwrap();
    assert_eq!(empty.performance_deficit().dim(), (0, 2));
    assert_eq!(empty.physical_feasibility_deficit().dim(), (0, 1));
}

/// Invalid settings fail before prediction, including invalid shared values even when both side weights override them.
#[test]
fn prediction_construction_rejects_invalid_settings_before_model_work() {
    for policy in [
        DeficitConversionPolicy {
            weight: Some(array![-1.0, 2.0, 3.0]),
            weight_lower_limit: Some(array![1.0]),
            weight_upper_limit: Some(array![1.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            upper_limit: Some(array![1.0, 2.0]),
            normalization_factor: Some(array![1.0, 2.0, 3.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            normalize_with_measure: true,
            ..Default::default()
        },
    ] {
        let calls = Cell::new(0);
        let group = PredictionGroup::new(
            |samples: ArrayView2<'_, f64>| {
                calls.set(calls.get() + 1);
                Ok(Array2::zeros((samples.nrows(), 1)))
            },
            policy,
            PredictionRange::Unrestricted,
        );
        assert!(group.is_err());
        assert_eq!(calls.get(), 0);
    }
}

/// An all-skipped query still requires the declared response width, even when the predictor receives zero rows.
#[test]
fn prepared_prediction_checks_response_width_for_all_skipped_queries() {
    let group = PredictionGroup::new(
        |samples: ArrayView2<'_, f64>| Ok(Array2::zeros((samples.nrows(), 1))),
        DeficitConversionPolicy {
            upper_limit: Some(array![1.0, 2.0]),
            ..Default::default()
        },
        PredictionRange::RejectAll,
    )
    .unwrap();
    let mut evaluator = FastForwardEvaluator::new(
        group,
        PredictionGroup::default_deficit(Array1::zeros(0)).unwrap(),
    );
    assert!(evaluator.evaluate(array![[0.0]].view()).is_err());
}
