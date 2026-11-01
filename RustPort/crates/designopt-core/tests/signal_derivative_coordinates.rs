//! Coordinate-grid validation and coefficient diagnostics expose sensitivity without changing global warning state.

use designopt_core::{
    SignalSpacing, finite_differences_coefficients_with_diagnostics, signal_derivative,
};
use ndarray::array;

/// Uniform physical coordinates recover polynomial derivatives at both endpoints and reject materially irregular large-origin grids.
#[test]
fn uniform_signal_coordinates_reproduce_polynomials_and_reject_large_origin_irregularity() {
    let coordinates = array![2.0, 2.25, 2.5, 2.75, 3.0];
    let values = coordinates.mapv(|value: f64| value.powi(3) + 1e6);
    let result = signal_derivative(
        values.view(),
        &SignalSpacing::Coordinates(coordinates.clone()),
        1,
        5,
    )
    .unwrap();
    for (&actual, &coordinate) in result.values.iter().zip(coordinates.iter()) {
        assert!((actual - 3.0 * coordinate * coordinate).abs() < 1e-8);
    }
    let irregular = array![1e12, 1e12 + 1.0, 1e12 + 2.001, 1e12 + 3.0, 1e12 + 4.0];
    assert!(
        signal_derivative(values.view(), &SignalSpacing::Coordinates(irregular), 1, 5).is_err()
    );
    assert!(signal_derivative(values.view(), &SignalSpacing::Step(1e-310), 1, 5).is_err());
}

/// A scaled stencil can be ill-conditioned while its finite polynomial weights remain available.
#[test]
fn coefficient_conditioning_is_reported_separately_from_valid_weights() {
    let ordinary =
        finite_differences_coefficients_with_diagnostics(array![-1.0, 0.0, 1.0].view(), 1, 1e-12)
            .unwrap();
    assert!(!ordinary.ill_conditioned);
    assert!(ordinary.reciprocal_condition > 0.1);
    let scaled =
        finite_differences_coefficients_with_diagnostics(array![-1e8, 0.0, 1e8].view(), 1, 1e-12)
            .unwrap();
    assert!(scaled.ill_conditioned);
    assert!((scaled.coefficients[0] + 5e-9).abs() < 1e-20);
    assert!((scaled.coefficients[2] - 5e-9).abs() < 1e-20);
    assert!(
        finite_differences_coefficients_with_diagnostics(
            array![-1.0, 0.0, 1.0].view(),
            1,
            f64::NAN
        )
        .is_err()
    );
}

/// Sequential division retains a finite second derivative when the squared physical step is subnormal.
#[test]
fn signal_derivatives_accept_steps_with_subnormal_squares() {
    let result = signal_derivative(
        array![0.0, 1e-300, 4e-300].view(),
        &SignalSpacing::Step(1e-160),
        2,
        3,
    )
    .unwrap();
    assert!(
        result
            .values
            .iter()
            .all(|value| (value / 2e20 - 1.0).abs() < 1e-12)
    );
    let constant = signal_derivative(
        array![1e6, 1e6, 1e6, 1e6, 1e6, 1e6, 1e6].view(),
        &SignalSpacing::Step(1.0),
        2,
        7,
    )
    .unwrap();
    assert!(constant.values.iter().all(|value| *value == 0.0));
}
