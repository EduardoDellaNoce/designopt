//! Protect exact segment kinematics, unreachable launch behavior, and refined cycloid travel time.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{InterpolationCurve, InterpolationMethod, Result};
use designopt_examples::bead::{
    CycloidReference, bead_curve_time, bead_polyline_time, brachistochrone_endpoint_error,
    solve_cycloid,
};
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

/// Signed endpoint errors retain direction and the series keeps horizontal accuracy near its switching angle.
#[test]
fn signed_cycloid_endpoint_errors_retain_sign_and_small_angle_accuracy() -> Result<()> {
    let residual = brachistochrone_endpoint_error([1.0, 1.0], [4.0, 2.0])?;
    assert!((residual[0] + 3.8414709848078967).abs() < 1e-14);
    assert!((residual[1] - 1.5403023058681398).abs() < 1e-14);
    for (angle, reference) in [
        (0.002, 1.333333066666692e-9),
        (0.999, 0.1580697381433786),
        (1.0, 0.1585290151921035),
        (1.5, 0.5025050133959456),
    ] {
        let value = brachistochrone_endpoint_error([1.0, angle], [reference, 0.0])?;
        assert!(value[0].abs() <= 4.0 * f64::EPSILON * reference);
    }
    let near_vertical =
        brachistochrone_endpoint_error([1e12, 1e-6], [1.6666666666665833e-7, 0.4999999999999583])?;
    assert!(near_vertical.iter().all(|value| value.abs() <= 1e-13));
    let inconsistent = CycloidReference {
        radius: 1.0,
        angle: 1.0,
        horizontal_distance: 4.0,
        vertical_distance: 2.0,
    };
    assert!(inconsistent.sample(2).is_err());
    Ok(())
}
