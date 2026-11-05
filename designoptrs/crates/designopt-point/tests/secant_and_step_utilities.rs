//! Protect damped secant updates and coordinate-wise representable progress.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::differentiation::{
    bfgs_inverse_update, damped_bfgs_hessian_update, is_negligible_step,
};
use ndarray::{Array2, array};

/// A positive secant pair preserves symmetry and maps the displacement to its gradient change.
#[test]
fn direct_update_satisfies_the_undamped_secant_equation() -> Result<()> {
    let original = Array2::eye(2);
    let step = array![1.0, 0.0];
    let change = array![2.0, 1.0];
    let (updated, record) = damped_bfgs_hessian_update(&original, step.view(), change.view())?;
    assert!(!record.skipped);
    assert_eq!(record.damping, 1.0);
    let expected = array![[2.0, 1.0], [1.0, 1.5]];
    assert!(
        updated
            .iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert!(
        updated
            .dot(&step)
            .iter()
            .zip(&change)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert_eq!(updated[(0, 1)], updated[(1, 0)]);
    assert_eq!(original, Array2::eye(2));
    Ok(())
}

/// Weak or negative curvature uses a positive damped secant pair instead of rejecting the update.
#[test]
fn direct_update_damps_weak_and_negative_curvature() -> Result<()> {
    for change in [-1.0, 2e-8, 1e-200] {
        let (updated, record) =
            damped_bfgs_hessian_update(&Array2::eye(1), array![1.0].view(), array![change].view())?;
        assert!(!record.skipped);
        assert!(record.damping < 1.0);
        assert!((updated[(0, 0)] - 0.2).abs() < 1e-14);
    }
    let (_, record) =
        damped_bfgs_hessian_update(&Array2::eye(1), array![1.0].view(), array![-1.0].view())?;
    assert!((record.damping - 0.4).abs() < 1e-14);
    Ok(())
}

/// Zero displacement and nonpositive model curvature keep the model. Overflow is a numerical error.
#[test]
fn skipped_model_updates_and_nonfinite_arithmetic_have_distinct_signals() -> Result<()> {
    for (matrix, step) in [(array![[1.0]], array![0.0]), (array![[-1.0]], array![1.0])] {
        let (updated, record) =
            damped_bfgs_hessian_update(&matrix, step.view(), array![1.0].view())?;
        assert!(record.skipped);
        assert_eq!(updated, matrix);
    }
    assert!(matches!(
        damped_bfgs_hessian_update(
            &Array2::eye(2),
            array![1.0, 0.0].view(),
            array![1.0, 1e200].view(),
        ),
        Err(DesignOptError::Numerical(_))
    ));
    let (unchanged, applied) =
        bfgs_inverse_update(&Array2::eye(1), array![1.0].view(), array![2.0].view(), 1.1)?;
    assert!(!applied);
    assert_eq!(unchanged, Array2::eye(1));
    Ok(())
}

/// One large reference coordinate cannot hide a meaningful displacement in another coordinate.
#[test]
fn step_classification_uses_each_coordinate_spacing_and_inclusive_threshold() -> Result<()> {
    let reference = array![[1.0, 1e6], [0.5, 2e6]];
    let (_, _, tolerance) = is_negligible_step(array![0.0, 0.0].view(), reference.view())?;
    assert_eq!(
        tolerance,
        array![10.0 * f64::EPSILON, 10.0 * (2e6_f64.next_up() - 2e6)]
    );
    assert!(!is_negligible_step(array![1e-10, 0.0].view(), reference.view())?.0);
    assert!(is_negligible_step(tolerance.view(), reference.view())?.0);
    let mut above = tolerance.clone();
    above[0] = above[0].next_up();
    assert!(!is_negligible_step(above.view(), reference.view())?.0);
    assert_eq!(
        is_negligible_step(array![].view(), Array2::zeros((0, 0)).view())?,
        (true, 0.0, array![])
    );
    Ok(())
}

/// Stable norms retain tiny and large finite diagnostic magnitudes independently of the decision.
#[test]
fn step_diagnostics_preserve_representable_extreme_scales() -> Result<()> {
    let (small, norm, _) =
        is_negligible_step(array![3e200, 4e200].view(), array![[0.0, 0.0]].view())?;
    assert!(!small);
    assert!((norm / 5e200 - 1.0).abs() < 1e-14);
    let (small, norm, tolerance) = is_negligible_step(
        array![f64::from_bits(1)].view(),
        Array2::zeros((0, 1)).view(),
    )?;
    assert!(small);
    assert_eq!(norm, f64::from_bits(1));
    assert_eq!(tolerance[0], 10.0 * f64::from_bits(1));
    let (small, norm, tolerance) =
        is_negligible_step(array![1.0].view(), array![[f64::MAX]].view())?;
    assert!(small && norm.is_finite() && tolerance[0].is_infinite());
    Ok(())
}

/// Invalid dimensions, nonfinite values, and asymmetric matrices return explicit input errors.
#[test]
fn invalid_secant_and_step_inputs_return_errors() -> Result<()> {
    for (matrix, step, change) in [
        (Array2::zeros((0, 0)), array![], array![]),
        (Array2::eye(2), array![1.0], array![1.0]),
        (Array2::eye(2), array![1.0, 0.0], array![1.0]),
        (
            array![[1.0, 1.0], [0.0, 1.0]],
            array![1.0, 0.0],
            array![2.0, 1.0],
        ),
        (array![[f64::NAN]], array![1.0], array![1.0]),
        (Array2::eye(1), array![f64::INFINITY], array![1.0]),
    ] {
        assert!(matches!(
            damped_bfgs_hessian_update(&matrix, step.view(), change.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    assert!(is_negligible_step(array![0.0].view(), array![[0.0, 1.0]].view()).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(is_negligible_step(array![value].view(), array![[0.0]].view()).is_err());
        assert!(is_negligible_step(array![0.0].view(), array![[value]].view()).is_err());
    }
    Ok(())
}
