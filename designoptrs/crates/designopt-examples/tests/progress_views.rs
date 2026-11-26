//! Behavior test of the progress-view converters: a gradient run converts to one aligned gradient step per record.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_examples::progress_views::gradient_steps;
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use ndarray::{ArrayView1, array};

/// Steepest descent with three retained iterations converts to three chained gradient steps.
///
/// Fixture: steepest descent on the Rosenbrock function from `[-1.2, 1]` in `[-2, 2]^2` with three iterations and
/// retained derivatives (the defaults). Expected: three steps with the iteration numbers 1, 2, 3; the first step
/// starts at the initial design, and step `k` starts at the design where step `k - 1` ended (exact comparison).
///
/// Regression: a shifted or duplicated step in the converted replay.
#[test]
fn steepest_descent_steps_convert_to_one_gradient_step_per_record() {
    let mut rosenbrock = |x: ArrayView1<'_, f64>| -> Result<f64> {
        let valley = x[1] - x[0] * x[0];
        Ok((1.0 - x[0]) * (1.0 - x[0]) + 100.0 * valley * valley)
    };
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let result = steepest_descent(
        &mut rosenbrock,
        array![-1.2, 1.0].view(),
        &bounds,
        &LocalOptions {
            max_iterations: 3,
            ..Default::default()
        },
        GradientCallbacks::default(),
    )
    .unwrap();
    let steps = gradient_steps(&result).unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(
        steps.iter().map(|step| step.iteration).collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert_eq!(steps[0].starting_point, result.initial_point.view());
    for pair in steps.windows(2) {
        assert_eq!(pair[1].starting_point, pair[0].point);
    }
}
