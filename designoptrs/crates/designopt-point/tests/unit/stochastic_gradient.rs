//! Stochastic update rules for a prescribed sequence without shuffling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Coordinate, StochasticGradientOptions};

/// Reddi, Kale and Kumar (2018), Theorem 1, drives Adam to the wrong bound.
#[test]
fn stochastic_gradient_reddi_online_counterexample() {
    // https://arxiv.org/pdf/1904.09237#page=10
    // Algorithms 1 and 2 omit bias correction and the denominator offset.
    let c = 3.0;
    let options = StochasticGradientOptions {
        beta1: 0.0,
        beta2: 1.0 / (1.0 + c * c),
        ..Default::default()
    };
    let mut adam = Coordinate::default();
    let mut amsgrad = Coordinate::default();
    let mut x = 1.0;
    let mut y = 1.0;
    for t in 1..=1500 {
        let gradient = if t % 3 == 1 { c } else { -1.0 };
        let rate = 0.5 / f64::from(t).sqrt();
        x = (x - rate * adam.adam(gradient, 0.0, &options)).clamp(-1.0, 1.0);
        y = (y - rate * amsgrad.amsgrad(gradient, 0.0, &options)).clamp(-1.0, 1.0);
    }
    assert_eq!(x, 1.0);
    // The last two negative gradients can move AMSGrad away from -1
    // by at most 1 / sqrt(1499 * 0.9 * 3^2) < 0.01.
    assert!(y < -0.99);
}
