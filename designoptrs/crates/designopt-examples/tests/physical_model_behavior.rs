//! Protect the analytic beam values used throughout the native learning path.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::{BeamParameters, crash_measures};
use ndarray::array;

/// Check SI response units and explicit rejection for nonpositive cross-section dimensions.
#[test]
fn beam_responses_match_linear_beam_theory() {
    let response = BeamParameters::default()
        .map(array![[0.04, 0.08], [0.0, 0.08]].view())
        .unwrap();
    let values = response.performance_measure();
    assert!((values[(0, 0)] - 25.12).abs() < 1e-12);
    assert!((values[(0, 1)] - 0.0009300595238095237).abs() < 1e-15);
    assert!((values[(0, 2)] - 23_437_500.0).abs() < 1e-8);
    assert!(values.row(1).iter().all(|value| *value == f64::INFINITY));
    assert_eq!(response.physical_feasibility_measure().dim(), (2, 0));
}

/// Check energy balance, peak-force acceleration, and inclusive zero-displacement behavior in SI units.
#[test]
fn crash_responses_match_energy_and_force_balances() {
    let response = crash_measures(
        array![
            [350e3, 500e3, 2000.0, 0.3, 0.3],
            [350e3, 500e3, 2000.0, 0.0, 0.0]
        ]
        .view(),
        15.6,
    )
    .unwrap();
    let values = response.performance_measure();
    assert!((values[(0, 0)] + 11640.0).abs() < 1e-8);
    assert_eq!(values[(0, 1)], 250.0);
    assert_eq!(values[(0, 2)], -150_000.0);
    assert!((values[(1, 0)] - 243360.0).abs() < 1e-8);
    assert!(crash_measures(array![[1.0, 1.0, 0.0, 0.3, 0.3]].view(), 15.6).is_err());
}
