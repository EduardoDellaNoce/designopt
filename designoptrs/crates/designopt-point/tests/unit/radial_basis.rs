//! Check cubic interpolation and the signed leave-one-out errors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::fit_radial_basis;
use ndarray::{Array1, Axis, Slice, array};

/// The affine tail reproduces a plane between samples.
#[test]
fn affine_response_is_exact_off_the_training_rows() {
    let points = array![[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
    let values = array![3., 7., 1., 5.];
    let model = fit_radial_basis(points.view(), values.view()).unwrap();
    let predictions = model.predict(array![[0.25, 0.5], [0.5, 0.]].view());
    assert!((predictions[0] - 3.0).abs() < 1e-13);
    assert!((predictions[1] - 5.0).abs() < 1e-13);
    assert!(model.loo_errors.iter().all(|e| e.abs() < 1e-13));
}

/// A large common offset must not introduce apparent interpolation errors.
#[test]
fn large_constant_has_zero_error() {
    let points = Array1::linspace(0., 1., 16).insert_axis(Axis(1));
    let values = Array1::from_elem(16, 1e15);
    let model = fit_radial_basis(points.view(), values.view()).unwrap();
    assert!(model.loo_errors.iter().all(|&e| e == 0.0));
}

/// The inverse diagonal must give the same signed errors as separate fits.
#[test]
fn leave_one_out_errors_match_refits() {
    let points = array![[0.], [0.2], [0.6], [0.8], [1.]];
    let values = array![1., 2., -1., 0., 4.];
    let model = fit_radial_basis(points.view(), values.view()).unwrap();
    let predictions = model.predict(points.view());
    for (i, &observation) in values.iter().enumerate() {
        assert!((predictions[i] - observation).abs() < 1e-13);
        let keep: Vec<_> = (0..points.nrows()).filter(|&j| j != i).collect();
        let reduced = fit_radial_basis(
            points.select(Axis(0), &keep).view(),
            values.select(Axis(0), &keep).view(),
        )
        .unwrap();
        let expected = observation - reduced.predict(points.row(i).insert_axis(Axis(0)))[0];
        assert!((model.loo_errors[i] - expected).abs() < 1e-12);
    }
}

/// A tiny inverse diagonal must not amplify roundoff in a nearly collinear fold.
#[test]
fn nearly_collinear_fold_reproduces_its_affine_response() {
    let points = array![[0., 0.], [1., 0.], [0.5, 5e-8], [0., 1.]];
    let model = fit_radial_basis(points.view(), points.column(1)).unwrap();
    assert!(model.loo_errors.iter().all(|e| e.abs() < 1e-13));
}

/// Restoring the intercept too early can round the error to the spacing of the observations.
#[test]
fn refit_preserves_error_on_a_large_baseline() {
    let points = array![[0., 0.], [1., 0.], [0.5, 3.0 * 2.0_f64.powi(-24)], [0., 1.]];
    for offset in [0., 1e15] {
        let values = array![0., 0., 1., 5_592_405.5] + offset;
        let model = fit_radial_basis(points.view(), values.view()).unwrap();
        assert!((model.loo_errors[3] - 1.0 / 6.0).abs() < 1e-8);
    }
}

/// Omitting the sole off-axis sample leaves only its own prediction unavailable.
#[test]
fn missing_affine_direction_prevents_only_the_affected_fit() {
    let points = array![[0., 0.], [0.5, 0.], [1., 0.], [0.3, 0.6]];
    let values = array![0., 0.5, 1., -1.];
    let model = fit_radial_basis(points.view(), values.view()).unwrap();
    assert_eq!(model.loo_errors[3], f64::INFINITY);
    assert!(model.loo_errors.iter().take(3).all(|e| e.is_finite()));
    assert!(
        fit_radial_basis(
            points.slice_axis(Axis(0), Slice::from(..3)),
            values.slice_axis(Axis(0), Slice::from(..3))
        )
        .is_none()
    );
    let duplicate = points.select(Axis(0), &[0, 1, 1, 3]);
    assert!(fit_radial_basis(duplicate.view(), values.view()).is_none());
}
