//! Protect exact segment kinematics, unreachable launch behavior, and refined cycloid travel time.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{InterpolationCurve, InterpolationMethod, Result};
use designopt_examples::bead::{bead_curve_time, bead_polyline_time, solve_cycloid};
use ndarray::array;

/// Compare a straight segment with constant tangential acceleration and verify smooth cycloid refinement independently.
#[test]
fn bead_segment_times_and_cycloid_refinement_follow_energy_conservation() -> Result<()> {
    let gravity = 9.8;
    let expected = 2.0 * 2.0_f64.sqrt() / (2.0_f64 * gravity).sqrt();
    let time = bead_polyline_time(array![0.0, 1.0].view(), array![1.0, 0.0].view(), gravity)?;
    assert!((time - expected).abs() < 1e-14);
    let straight = InterpolationCurve::new(
        array![0.0, 1.0],
        array![1.0, 0.0],
        InterpolationMethod::Linear,
        false,
    )?;
    assert!((bead_curve_time(&straight, 16, gravity)? - expected).abs() < 1e-14);
    assert_eq!(
        bead_polyline_time(
            array![0.0, 0.5, 1.0].view(),
            array![1.0, 1.0, 0.0].view(),
            gravity
        )?,
        f64::INFINITY
    );
    assert!(
        bead_polyline_time(
            array![0.0, 0.5, 1.0].view(),
            array![1.0, 1.1, 0.0].view(),
            gravity
        )
        .is_err()
    );
    let reference = solve_cycloid(1.0, 1.0)?;
    let analytic = reference.travel_time(gravity)?;
    let coarse = reference.sample(9)?;
    let fine = reference.sample(513)?;
    let coarse_error =
        (bead_polyline_time(coarse.column(0), coarse.column(1), gravity)? - analytic).abs();
    let fine_error =
        (bead_polyline_time(fine.column(0), fine.column(1), gravity)? - analytic).abs();
    assert!(fine_error < coarse_error && fine_error < 1e-5);
    assert_eq!(fine.row(0), array![0.0, 1.0]);
    assert_eq!(fine.row(512), array![1.0, 0.0]);
    Ok(())
}
