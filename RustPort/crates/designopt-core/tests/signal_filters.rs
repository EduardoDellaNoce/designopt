//! Analytic signal behavior protects filter startup, recurrence, continuation, and smoothing.

use designopt_core::{
    FilterKind, FilterOptions, FilterTimeConstantPolicy, derivative_with_low_pass_filter,
    filter_first_order, low_pass_filter_first_order, spencer_smoothing,
};
use ndarray::{Array1, Axis, Slice, array};

/// Irregular affine signals retain their exact slope, and low-pass clamps retain the Python rule.
#[test]
fn irregular_affine_derivatives_and_low_pass_clamping_follow_the_equations() {
    let times = array![0.0, 0.1, 0.3, 0.6, 1.0];
    let signal = times.mapv(|time| 3.0 * time + 2.0);
    let derivative = derivative_with_low_pass_filter(signal.view(), times.view(), 0.01, 3).unwrap();
    assert!(derivative.iter().all(|value| (value - 3.0).abs() < 1e-12));
    let small = low_pass_filter_first_order(signal.view(), times.view(), 0.01).unwrap();
    let clamped = low_pass_filter_first_order(signal.view(), times.view(), 0.4).unwrap();
    assert_eq!(small[0], signal[0]);
    assert!(
        small
            .iter()
            .zip(clamped.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14)
    );
    assert!(small[4] < signal[4]);
    let invalid = FilterOptions {
        time_constant: 0.01,
        time_constant_policy: FilterTimeConstantPolicy::Error,
        ..Default::default()
    };
    assert!(
        filter_first_order(signal.view(), times.view(), FilterKind::LowPass, &invalid).is_err()
    );
}

/// State continuation reproduces one-pass filtering when the same effective time constant is retained.
#[test]
fn continuation_retains_filter_state_across_chunks() {
    let times = Array1::linspace(0.0, 1.0, 11);
    let signal = times.mapv(|time: f64| (time * 3.0).sin());
    let options = FilterOptions {
        time_constant: 0.2,
        ..Default::default()
    };
    for kind in [FilterKind::LowPass, FilterKind::Derivative] {
        let complete = filter_first_order(signal.view(), times.view(), kind, &options).unwrap();
        let first = filter_first_order(
            signal.slice_axis(Axis(0), Slice::from(..6)),
            times.slice_axis(Axis(0), Slice::from(..6)),
            kind,
            &options,
        )
        .unwrap();
        let next_options = FilterOptions {
            continuation_state: Some(first.state),
            ..options.clone()
        };
        let second = filter_first_order(
            signal.slice_axis(Axis(0), Slice::from(6..)),
            times.slice_axis(Axis(0), Slice::from(6..)),
            kind,
            &next_options,
        )
        .unwrap();
        for (offset, value) in second.values.iter().enumerate() {
            assert!((value - complete.values[offset + 6]).abs() < 1e-14);
        }
        assert_eq!(second.state, complete.state);
    }
}

/// Spencer and edge rules preserve cubic polynomials and the declared endpoint samples.
#[test]
fn spencer_smoothing_preserves_cubic_trends_and_finite_extreme_constants() {
    let signal = Array1::from_iter((0..25).map(|index| {
        let x = index as f64 / 10.0;
        x * x * x + 2.0 * x - 1.0
    }));
    let smooth = spencer_smoothing(signal.view()).unwrap();
    assert!(
        signal
            .iter()
            .zip(smooth.iter())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert_eq!(smooth[0], signal[0]);
    let constant = Array1::from_elem(25, 1e300);
    assert!(
        spencer_smoothing(constant.view())
            .unwrap()
            .iter()
            .all(|value| (value / 1e300 - 1.0).abs() < 1e-14)
    );
    assert!(spencer_smoothing(array![1.0, 2.0].view()).is_err());
}
