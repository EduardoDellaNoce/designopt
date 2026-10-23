//! Protect direct secant updates and finite scale-aware step classification.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::differentiation::{bfgs_hessian_update, is_negligible_step};
use ndarray::{Array1, Array2, array};

/// The Python hand fixture gives a symmetric matrix mapping displacement to gradient change.
#[test]
fn direct_update_satisfies_the_secant_equation() -> Result<()> {
    let original = Array2::eye(2);
    let step = array![1.0, 0.0];
    let change = array![2.0, 1.0];
    let (updated, applied) = bfgs_hessian_update(&original, step.view(), change.view(), 1e-12)?;
    assert!(applied);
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

/// Relative guards accept small positive changes instead of applying an absolute curvature floor.
#[test]
fn direct_update_retains_small_positive_curvature() -> Result<()> {
    let (updated, applied) = bfgs_hessian_update(
        &Array2::eye(1),
        array![1e-4].view(),
        array![2e-12].view(),
        1e-12,
    )?;
    assert!(applied);
    assert!((updated[(0, 0)] / 2e-8 - 1.0).abs() < 1e-8);
    // Normalizing rank-one factors preserves a representable term whose raw square would underflow.
    let (tiny, applied) = bfgs_hessian_update(
        &Array2::eye(1),
        array![1.0].view(),
        array![1e-200].view(),
        1e-12,
    )?;
    assert!(applied);
    assert!((tiny[(0, 0)] / 1e-200 - 1.0).abs() < 1e-12);
    Ok(())
}

/// Both relative denominators and finite arithmetic can reject an update without changing the model.
#[test]
fn unusable_curvature_and_arithmetic_leave_the_hessian_unchanged() -> Result<()> {
    for (matrix, step, change, tolerance) in [
        (Array2::eye(2), array![1.0, 0.0], array![-1.0, 0.0], 1e-12),
        (Array2::eye(2), array![1.0, 0.0], array![1e-14, 1.0], 1e-12),
        (
            array![[1e-14, 1.0], [1.0, 2.0]],
            array![1.0, 0.0],
            array![1.0, 0.0],
            1e-12,
        ),
        (
            array![[-1.0, 0.0], [0.0, 1.0]],
            array![1.0, 0.0],
            array![1.0, 0.0],
            1e-12,
        ),
        (
            Array2::eye(2),
            array![f64::MAX, 0.0],
            array![f64::MAX, 0.0],
            1e-12,
        ),
        (Array2::eye(2), array![1.0, 0.0], array![1.0, 1e200], 0.0),
    ] {
        let (updated, applied) =
            bfgs_hessian_update(&matrix, step.view(), change.view(), tolerance)?;
        assert!(!applied);
        assert_eq!(updated, matrix);
    }
    Ok(())
}

/// Step decisions expose the Euclidean norm and include equality at the reference-scaled threshold.
#[test]
fn step_classification_uses_the_reported_scale_and_inclusive_threshold() -> Result<()> {
    let epsilon_root = f64::EPSILON.sqrt();
    let (small, norm, tolerance) =
        is_negligible_step(array![3e-9, 4e-9].view(), array![3.0, 4.0].view())?;
    assert!(small);
    assert!((norm / 5e-9 - 1.0).abs() < 1e-14);
    assert_eq!(tolerance, 5.0 * epsilon_root);
    assert!(is_negligible_step(array![epsilon_root].view(), array![0.0].view())?.0);
    let above = f64::from_bits(epsilon_root.to_bits() + 1);
    assert!(!is_negligible_step(array![above].view(), array![0.0].view())?.0);
    let empty = Array1::zeros(0);
    assert_eq!(
        is_negligible_step(empty.view(), empty.view())?,
        (true, 0.0, epsilon_root)
    );
    // Reference vectors can include both endpoints, so their length need not match the displacement.
    assert!(!is_negligible_step(array![1.0].view(), array![0.0, 1.0].view())?.0);
    Ok(())
}

/// Scaled norms preserve finite large and tiny displacements and avoid raw reference-norm overflow.
#[test]
fn step_diagnostics_preserve_representable_extreme_scales() -> Result<()> {
    let (small, norm, _) = is_negligible_step(array![3e200, 4e200].view(), array![0.0].view())?;
    assert!(!small);
    assert!((norm / 5e200 - 1.0).abs() < 1e-14);
    let (small, norm, _) =
        is_negligible_step(array![f64::from_bits(1)].view(), array![0.0].view())?;
    assert!(small);
    assert_eq!(norm, f64::from_bits(1));
    let (small, _, tolerance) =
        is_negligible_step(array![1.0].view(), array![f64::MAX, f64::MAX].view())?;
    assert!(small && tolerance.is_finite());
    assert!((tolerance / (f64::MAX * f64::EPSILON.sqrt()) - 2.0_f64.sqrt()).abs() < 1e-14);
    assert!(matches!(
        is_negligible_step(
            array![f64::MAX, f64::MAX].view(),
            array![f64::MAX, f64::MAX].view()
        ),
        Err(DesignOptError::Numerical(_))
    ));
    Ok(())
}

/// Invalid numerical schemas fail explicitly instead of panicking or producing a classification.
#[test]
fn invalid_secant_and_step_inputs_return_errors() -> Result<()> {
    for (matrix, step, change, tolerance) in [
        (Array2::zeros((0, 0)), array![], array![], 1e-12),
        (Array2::eye(2), array![1.0], array![1.0], 1e-12),
        (Array2::eye(2), array![1.0, 0.0], array![1.0], 1e-12),
        (
            array![[1.0, 1.0], [0.0, 1.0]],
            array![1.0, 0.0],
            array![2.0, 1.0],
            1e-12,
        ),
        (array![[f64::NAN]], array![1.0], array![1.0], 1e-12),
        (Array2::eye(1), array![f64::INFINITY], array![1.0], 1e-12),
        (Array2::eye(1), array![1.0], array![1.0], f64::NAN),
        (Array2::eye(1), array![1.0], array![1.0], -1.0),
        (Array2::eye(1), array![1.0], array![1.0], 1.0),
    ] {
        assert!(matches!(
            bfgs_hessian_update(&matrix, step.view(), change.view(), tolerance),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            is_negligible_step(array![value].view(), array![0.0].view()),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert!(matches!(
            is_negligible_step(array![0.0].view(), array![value].view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    Ok(())
}
