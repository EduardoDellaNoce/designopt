//! Protects the plain trajectories that result figures read from point-optimization results.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{ArrayView1, array};

/// A gradient trajectory starts with the initial design at iteration 0 and keeps the retained
/// iteration numbers and the design of each retained gradient.
///
/// Fixture: steepest descent on `(x0 - 1)^2 + 10 (x1 + 2)^2` from `[4, 3]` in `[-5, 5]^2`, with
/// retained history and derivatives and `history_stride: 2`. The unequal curvatures make steepest
/// descent zigzag over several iterations, so the retained record numbers have gaps (an isotropic
/// quadratic converges in one step). Expect `iterations[0] == 0`, the initial design in row 0, the
/// record iteration numbers with their gaps, designs, and scalars copied unchanged, and each
/// retained gradient at the starting design of its record. Comparisons are exact, because the
/// trajectory copies values.
/// Regression: renumbered sparse history, or a gradient attached to the wrong design.
#[test]
fn gradient_trajectory_keeps_the_initial_design_and_retained_iteration_numbers() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut objective =
        |point: ArrayView1<'_, f64>| Ok((point[0] - 1.0).powi(2) + 10.0 * (point[1] + 2.0).powi(2));
    let options = LocalOptions {
        retain_history: true,
        retain_derivatives: true,
        history_stride: 2,
        objective_tolerance: 1e-14,
        gradient_tolerance: 1e-10,
        ..Default::default()
    };
    let result = steepest_descent(
        &mut objective,
        array![4.0, 3.0].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )?;
    assert!(!result.history.is_empty());
    let trajectory = result.trajectory();
    let rows = result.history.len() + 1;
    assert_eq!(trajectory.points.nrows(), rows);
    assert_eq!(trajectory.iterations.len(), rows);
    assert_eq!(trajectory.objective_values.len(), rows);
    assert_eq!(trajectory.gradients.len(), rows);
    assert_eq!(trajectory.feasible.len(), rows);
    assert_eq!(trajectory.iterations[0], 0.0);
    assert_eq!(trajectory.points.row(0), result.initial_point);
    assert_eq!(
        trajectory.objective_values[0],
        result.initial_objective_value
    );
    assert!(trajectory.gradients[0].is_none());
    for (k, record) in result.history.iter().enumerate() {
        assert_eq!(trajectory.iterations[k + 1], record.iteration as f64);
        assert_eq!(trajectory.points.row(k + 1), record.point);
        assert_eq!(
            trajectory.objective_values[k + 1],
            Some(record.objective_value)
        );
        let gradient = trajectory.gradients[k + 1]
            .as_ref()
            .expect("retained derivatives give a gradient per record");
        assert_eq!(gradient.origin, record.starting_point);
        assert_eq!(Some(&gradient.gradient), record.gradient.as_ref());
        assert_eq!(trajectory.feasible[k + 1], None);
    }
    assert!(
        trajectory
            .iterations
            .windows(2)
            .all(|pair| pair[1] > pair[0])
    );
    // Sparse retention leaves a gap that the trajectory keeps.
    assert!(
        trajectory
            .iterations
            .windows(2)
            .any(|pair| pair[1] - pair[0] > 1.0)
    );
    Ok(())
}
