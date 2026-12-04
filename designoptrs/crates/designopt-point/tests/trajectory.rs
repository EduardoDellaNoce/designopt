//! Protects the plain trajectories that result figures read from point-optimization results.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{ArrayView1, array};

/// A gradient trajectory starts with the initial design and keeps the retained iteration numbers and gradient designs.
#[test]
fn gradient_trajectory_keeps_the_initial_design_and_retained_iteration_numbers() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut objective =
        |point: ArrayView1<'_, f64>| Ok((point[0] - 1.0).powi(2) + 10.0 * (point[1] + 2.0).powi(2));
    let options = LocalOptions {
        retain_history: true,
        retain_derivatives: true,
        // Unequal curvatures make steepest descent zigzag, so the retained record numbers have gaps.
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
