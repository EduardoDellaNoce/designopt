//! Target behavior for range-safe measures and explicit sampling work budgets.

use designopt_core::{
    BoxRegionSamplingOptions, BoxSamplingMethod, DesignBox, DesignOptError, HitAndRunOptions,
    LatinHypercubeOptions, RaySearchStrategy, RegionLineSearchOptions, RegionLineSearchTermination,
    box_measure, region_limit_line_search, sample_box_region, sample_hit_and_run,
};
use ndarray::{Array1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Binary scaling retains compensating widths and applies exponent weights before the final range decision.
#[test]
fn box_measures_preserve_compensating_factors_and_relative_weights() {
    let compensated =
        DesignBox::new(Array1::zeros(4), array![1e-200, 1e-200, 1e200, 1e200]).unwrap();
    assert!((box_measure(&compensated, 1.0, None, None).unwrap() - 1.0).abs() < 1e-14);
    let wide = DesignBox::new(array![-1e308, 0.0], array![1e308, 1e-308]).unwrap();
    assert!((wide.measure().unwrap() - 2.0).abs() < 1e-14);
    let candidate = DesignBox::new(array![0.0, 0.0], array![1.0, 2.0]).unwrap();
    let reference = DesignBox::new(array![0.0, 0.0], array![2.0, 4.0]).unwrap();
    assert!(
        (box_measure(
            &candidate,
            1.0,
            Some(array![2.0, 1.0].view()),
            Some(&reference)
        )
        .unwrap()
            - 0.125)
            .abs()
            < 1e-15
    );
    let tiny = DesignBox::new(Array1::zeros(2), array![1e-200, 1e-200]).unwrap();
    assert_eq!(tiny.measure().unwrap(), 0.0);
}

/// Unit weights retain extreme reference compensation, range signals, and ties-to-even subnormal rounding.
#[test]
fn unit_weight_measures_keep_reference_compensation_and_final_rounding() {
    let high = 2.0_f64.powi(900);
    let low = 2.0_f64.powi(-900);
    let compensated = DesignBox::new(Array1::zeros(4), array![high, high, low, low]).unwrap();
    let relative = DesignBox::new(Array1::zeros(4), array![high, low, 1.0, 1.0]).unwrap();
    let reference = DesignBox::new(Array1::zeros(4), array![low, high, 1.0, 1.0]).unwrap();
    let scalar = array![1.0];
    let per_coordinate = Array1::ones(4);
    for weights in [None, Some(scalar.view()), Some(per_coordinate.view())] {
        assert_eq!(box_measure(&compensated, 1.0, weights, None).unwrap(), 1.0);
        assert_eq!(
            box_measure(&relative, 1.0, weights, Some(&reference)).unwrap(),
            1.0
        );
    }
    let overflow = DesignBox::new(Array1::zeros(2), array![high, high]).unwrap();
    let underflow = DesignBox::new(Array1::zeros(2), array![low, low]).unwrap();
    assert_eq!(
        box_measure(&overflow, 1.0, Some(scalar.view()), None).unwrap(),
        f64::INFINITY
    );
    assert_eq!(
        box_measure(&underflow, 1.0, Some(scalar.view()), None).unwrap(),
        0.0
    );
    let subnormal = DesignBox::new(array![0.0], array![f64::from_bits(1)]).unwrap();
    for (factor, expected_bits) in [(0.5, 0), (0.75, 1), (1.5, 2)] {
        assert_eq!(
            box_measure(&subnormal, factor, Some(scalar.view()), None)
                .unwrap()
                .to_bits(),
            expected_bits
        );
    }
    let fixed = DesignBox::new(array![0.0], array![0.0]).unwrap();
    assert!(box_measure(&fixed, 0.0, Some(scalar.view()), Some(&fixed)).is_err());
}

/// Large requested iteration counts stop at floating-point stagnation and charge only actual predicate rows.
#[test]
fn ray_bracketing_accepts_large_limits_and_stops_before_stalled_callbacks() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut actual = 0;
    let mut predicate = |rows: ArrayView2<'_, f64>| {
        actual += rows.nrows();
        Ok(rows.column(0).mapv(|value| value < 0.3))
    };
    let result = region_limit_line_search(
        Some(&mut predicate),
        array![[0.0]].view(),
        array![[1.0]].view(),
        &bounds,
        &RegionLineSearchOptions {
            max_iterations: 2000,
            first_search: RaySearchStrategy::Bracketing,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.criterion_rows, actual);
    assert!(actual < 200);
    assert_eq!(
        result.termination,
        vec![RegionLineSearchTermination::PrecisionLimit]
    );
}

/// A final partial Latin batch uses its own strata, never crosses the proposal cap, and ends with an error.
#[test]
fn box_sampling_caps_the_final_latin_batch() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut batches = Vec::new();
    let mut reject = |rows: ArrayView2<'_, f64>| {
        batches.push(rows.to_owned());
        Ok(Array1::from_elem(rows.nrows(), false))
    };
    let result = sample_box_region(
        &bounds,
        4,
        &mut ChaCha8Rng::seed_from_u64(1),
        Some(&mut reject),
        &BoxSamplingMethod::LatinHypercube(LatinHypercubeOptions {
            scramble: false,
            ..Default::default()
        }),
        &BoxRegionSamplingOptions {
            max_proposals: Some(7),
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(DesignOptError::Numerical(message)) if message.starts_with("proposal limit reached"))
    );
    assert_eq!(
        batches.iter().map(|rows| rows.nrows()).collect::<Vec<_>>(),
        vec![4, 3]
    );
    let mut last = batches[1].column(0).to_vec();
    last.sort_by(f64::total_cmp);
    for (actual, expected) in last.iter().zip([1.0 / 6.0, 0.5, 5.0 / 6.0]) {
        assert!((actual - expected).abs() < 1e-15);
    }
}

/// Transition budgets reject an unaffordable chain before initialization calls its predicate.
#[test]
fn hybrid_transition_budget_precedes_predicate_work() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut calls = 0;
    let mut predicate = |rows: ArrayView2<'_, f64>| {
        calls += 1;
        Ok(Array1::from_elem(rows.nrows(), true))
    };
    let result = sample_hit_and_run(
        &bounds,
        2,
        &mut ChaCha8Rng::seed_from_u64(2),
        &mut predicate,
        &HitAndRunOptions {
            burn_in_steps: 1,
            thinning_steps: 2,
            max_steps: Some(4),
            ..Default::default()
        },
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls, 0);
}
