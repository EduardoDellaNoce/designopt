//! Requirement conversion retains physical limit signs and explicit numerical failures.

use designopt_core::{DeficitConversionPolicy, measure_to_deficit};
use ndarray::{Array2, array};

/// Two-sided limits use span normalization and side-specific sign-aware weights.
#[test]
fn finite_limits_normalization_and_weights_have_analytic_deficits() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![0.0]),
        upper_limit: Some(array![10.0]),
        weight_lower_limit: Some(array![2.0]),
        ..Default::default()
    };
    let (deficit, factors) =
        measure_to_deficit(array![[-5.0], [5.0], [15.0]].view(), &policy).unwrap();
    assert_eq!(factors, array![10.0]);
    assert_eq!(deficit, array![[1.0], [-0.25], [0.5]]);
    let explicit = DeficitConversionPolicy {
        normalization_factor: Some(array![2.0]),
        ..policy
    };
    let (deficit, factors) = measure_to_deficit(array![[12.0]].view(), &explicit).unwrap();
    assert_eq!(deficit, array![[1.0]]);
    assert_eq!(factors, array![2.0]);
}

/// The rejection setting marks every positive-infinity measure as rejected. Without it, the limits decide.
/// This protects the model-rejection signal in columns that have no active upper limit.
#[test]
fn reject_positive_infinity_overrides_the_limits_of_a_lower_only_column() {
    let measures = array![[f64::INFINITY], [3.0]];
    let lower_only = DeficitConversionPolicy {
        lower_limit: Some(array![0.0]),
        upper_limit: Some(array![f64::NAN]),
        ..Default::default()
    };
    let (by_limits, _) = measure_to_deficit(measures.view(), &lower_only).unwrap();
    assert_eq!(by_limits[(0, 0)], f64::NEG_INFINITY);
    let rejecting = DeficitConversionPolicy {
        reject_positive_infinity: true,
        ..lower_only
    };
    let (rejected, _) = measure_to_deficit(measures.view(), &rejecting).unwrap();
    assert_eq!(rejected[(0, 0)], f64::INFINITY);
    assert!(rejected[(1, 0)].is_finite());
}

/// Inactive limits preserve infinite response arithmetic. Restrictive infinite limits fail as configuration errors.
#[test]
fn inactive_limits_infinite_responses_and_empty_batches_remain_valid() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![f64::NAN]),
        upper_limit: Some(array![f64::NAN]),
        ..Default::default()
    };
    let (deficit, factors) = measure_to_deficit(
        array![[f64::INFINITY], [f64::NEG_INFINITY], [3.0]].view(),
        &policy,
    )
    .unwrap();
    assert!(deficit.iter().all(|x| *x == f64::NEG_INFINITY));
    assert_eq!(factors, array![1.0]);
    let upper = DeficitConversionPolicy::default();
    let (deficit, _) =
        measure_to_deficit(array![[f64::NEG_INFINITY], [f64::INFINITY]].view(), &upper).unwrap();
    assert_eq!(deficit, array![[f64::NEG_INFINITY], [f64::INFINITY]]);
    let restrictive = DeficitConversionPolicy {
        lower_limit: Some(array![f64::INFINITY]),
        upper_limit: Some(array![f64::INFINITY]),
        ..Default::default()
    };
    assert!(measure_to_deficit(array![[f64::INFINITY], [2.0]].view(), &restrictive).is_err());
    let restrictive_upper = DeficitConversionPolicy {
        upper_limit: Some(array![f64::NEG_INFINITY]),
        ..Default::default()
    };
    assert!(measure_to_deficit(array![[f64::NEG_INFINITY]].view(), &restrictive_upper).is_err());
    assert_eq!(
        measure_to_deficit(Array2::zeros((0, 1)).view(), &upper)
            .unwrap()
            .0
            .dim(),
        (0, 1)
    );
    assert_eq!(
        measure_to_deficit(Array2::zeros((3, 0)).view(), &upper)
            .unwrap()
            .0
            .dim(),
        (3, 0)
    );
    assert!(measure_to_deficit(array![[f64::NAN]].view(), &upper).is_err());
}

/// Invalid scalar weights and normalization remain invalid for zero-column requirement groups.
#[test]
fn empty_requirement_groups_validate_supplied_scalars_before_broadcasting() {
    for policy in [
        DeficitConversionPolicy {
            weight: Some(array![-1.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            weight_lower_limit: Some(array![0.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            weight_upper_limit: Some(array![f64::INFINITY]),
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
    ] {
        assert!(measure_to_deficit(Array2::zeros((1, 0)).view(), &policy).is_err());
        assert!(measure_to_deficit(Array2::zeros((0, 0)).view(), &policy).is_err());
    }
}

/// Automatic scales can use observed data, while invalid options and unrepresentable results fail.
#[test]
fn automatic_scales_and_numerical_failures_are_explicit() {
    let policy = DeficitConversionPolicy {
        upper_limit: Some(array![f64::INFINITY]),
        normalize_with_measure: true,
        ..Default::default()
    };
    assert_eq!(
        measure_to_deficit(array![[2.0], [6.0]].view(), &policy)
            .unwrap()
            .1,
        array![4.0]
    );
    let large = DeficitConversionPolicy {
        lower_limit: Some(array![-1e308]),
        upper_limit: Some(array![1e308]),
        normalization_factor: Some(array![1e308]),
        ..Default::default()
    };
    let (deficit, _) = measure_to_deficit(array![[1e308]].view(), &large).unwrap();
    assert_eq!(deficit, array![[0.0]]);
    let invalid = DeficitConversionPolicy {
        normalization_factor: Some(array![0.0]),
        ..Default::default()
    };
    assert!(measure_to_deficit(Array2::zeros((0, 1)).view(), &invalid).is_err());
    let overflow = DeficitConversionPolicy {
        normalization_factor: Some(array![1e-308]),
        ..Default::default()
    };
    assert!(measure_to_deficit(array![[1e308]].view(), &overflow).is_err());
}
