//! Protect the optional numerical derivative formulas and the probe rows that each one saves.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use designopt_point::differentiation::{
    CoordinateControl, finite_difference_gradient, finite_difference_jacobian,
};
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, modified_newton};
use designopt_point::least_squares::{
    LeastSquaresOptions, LevenbergMarquardtOptions, levenberg_marquardt,
};
use designopt_point::trust_region::{TrustRegionOptions, trust_region};
use designopt_point::{
    DEFAULT_FORWARD_GRADIENT_STEP, FirstDerivativeStencil, HessianDifferences,
    LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs,
};
use ndarray::{Array1, ArrayView1, array};

/// Evaluate a coupled three-variable quadratic with Hessian [[2,3,1],[3,8,0],[1,0,2]].
fn coupled_quadratic(x: ArrayView1<'_, f64>) -> f64 {
    x[0] * x[0] + 3.0 * x[0] * x[1] + 4.0 * x[1] * x[1] + x[2] * x[2] + x[0] * x[2] - x[0]
}

/// Protect against a forward option that loses convergence or still evaluates two probes per variable.
/// Forward differences must also stay inside the box at an upper face by using the backward form.
#[test]
fn forward_differences_converge_with_fewer_rows_and_stay_inside_the_box() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0, -5.0, -5.0], array![5.0, 5.0, 5.0])?;
    let mut rows = Vec::new();
    for stencil in [
        FirstDerivativeStencil::Central,
        FirstDerivativeStencil::Forward,
    ] {
        let mut objective = |x: ArrayView1<'_, f64>| {
            assert!(bounds.contains(x));
            Ok(coupled_quadratic(x))
        };
        let step = match stencil {
            FirstDerivativeStencil::Central => designopt_point::DEFAULT_GRADIENT_STEP,
            FirstDerivativeStencil::Forward => DEFAULT_FORWARD_GRADIENT_STEP,
        };
        let result = limited_memory_bfgs(
            &mut objective,
            array![5.0, 1.0, -2.0].view(),
            &bounds,
            &LimitedMemoryBfgsOptions {
                gradient_stencil: stencil,
                gradient_step: step.into(),
                ..Default::default()
            },
            None,
            None,
        )?;
        assert!(result.success, "{stencil:?}: {:?}", result.status);
        // The minimizer solves H x = (1, 0, 0) with H = [[2,3,1],[3,8,0],[1,0,2]].
        let expected = array![8.0 / 3.0, -1.0, -4.0 / 3.0];
        for (found, wanted) in result.point.iter().zip(&expected) {
            assert!(
                (found - wanted).abs() < 1e-4,
                "{stencil:?}: {}",
                result.point
            );
        }
        rows.push(result.counts.objective);
    }
    // A forward gradient costs one probe per free variable instead of two.
    assert!(rows[1] < rows[0], "{rows:?}");

    let mut calls = 0;
    let mut residual = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(array![x[0] - 1.0, 2.0 * (x[1] - x[0] * x[0]), x[1] - 0.5])
    };
    let result = levenberg_marquardt(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &LevenbergMarquardtOptions {
            common: LeastSquaresOptions {
                jacobian_stencil: FirstDerivativeStencil::Forward,
                jacobian_step: DEFAULT_FORWARD_GRADIENT_STEP,
                gradient_tolerance: 1e-6,
                ..Default::default()
            },
            ..Default::default()
        },
        None,
        None,
    )?;
    assert!(result.success, "{:?}", result.status);
    // The start, one trial per iteration, and one residual row per variable for each Jacobian.
    assert_eq!(calls, result.counts.objective);
    assert_eq!(
        result.counts.objective,
        1 + result.n_iterations + 2 * result.counts.gradient
    );
    Ok(())
}

/// Protect against a two-probe mixed formula that is inexact on a quadratic or evaluates four probes per pair.
#[test]
fn two_probe_mixed_hessian_is_exact_for_quadratics_with_fewer_rows() -> Result<()> {
    let bounds = PointBounds::unbounded(3)?;
    let exact = array![[2.0, 3.0, 1.0], [3.0, 8.0, 0.0], [1.0, 0.0, 2.0]];
    let mut first_rows = Vec::new();
    for differences in [
        HessianDifferences::ObjectiveFourProbe,
        HessianDifferences::ObjectiveTwoProbe,
    ] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(coupled_quadratic(x));
        let result = trust_region(
            &mut objective,
            array![0.5, -0.25, 1.0].view(),
            &bounds,
            &TrustRegionOptions {
                max_iterations: 1,
                hessian_differences: differences,
                ..Default::default()
            },
            None,
            None,
            None,
        )?;
        let record = &result.history[0];
        let hessian = record.hessian.as_ref().expect("retained Hessian");
        for (found, wanted) in hessian.iter().zip(exact.iter()) {
            assert!((found - wanted).abs() < 1e-6, "{differences:?}: {hessian}");
        }
        first_rows.push(record.counts.objective);
    }
    // Three variables have three pairs. Four probes per pair become two.
    assert_eq!(first_rows[0] - first_rows[1], 6, "{first_rows:?}");
    Ok(())
}

/// Protect against a gradient-difference Hessian that spends objective rows or needs no gradient callback.
#[test]
fn gradient_differences_form_the_hessian_from_gradient_calls() -> Result<()> {
    let bounds = PointBounds::unbounded(3)?;
    let mut objective_rows = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        objective_rows += 1;
        Ok(coupled_quadratic(x))
    };
    let mut gradient = |x: ArrayView1<'_, f64>| {
        Ok(array![
            2.0 * x[0] + 3.0 * x[1] + x[2] - 1.0,
            3.0 * x[0] + 8.0 * x[1],
            2.0 * x[2] + x[0]
        ])
    };
    let options = LocalOptions {
        max_iterations: 1,
        hessian_differences: HessianDifferences::GradientDifferences,
        ..Default::default()
    };
    let result = modified_newton(
        &mut objective,
        array![0.5, -0.25, 1.0].view(),
        &bounds,
        &options,
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        None,
    )?;
    let record = &result.history[0];
    let hessian = record.hessian.as_ref().expect("retained Hessian");
    let exact = array![[2.0, 3.0, 1.0], [3.0, 8.0, 0.0], [1.0, 0.0, 2.0]];
    for (found, wanted) in hessian.iter().zip(exact.iter()) {
        assert!((found - wanted).abs() < 1e-6, "{hessian}");
    }
    // One gradient at the start and two central probes per variable for the Hessian.
    assert_eq!(record.counts.analytic_gradient, Some(1 + 6));
    assert_eq!(record.counts.hessian, 1);
    // Only the start and the line search used objective rows.
    let search_rows = record.line_search.as_ref().expect("search").n_evaluations;
    assert_eq!(record.counts.objective, 1 + search_rows);

    let mut plain = |x: ArrayView1<'_, f64>| Ok(coupled_quadratic(x));
    let missing = modified_newton(
        &mut plain,
        array![0.5, -0.25, 1.0].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
        None,
    );
    assert!(matches!(missing, Err(DesignOptError::InvalidInput(_))));
    Ok(())
}

/// Protect against equal trust-region steps that evaluate the axial probes twice per new design.
#[test]
fn equal_trust_region_steps_share_axial_samples_with_the_gradient() -> Result<()> {
    let bounds = PointBounds::unbounded(2)?;
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + 3.0 * x[0] * x[1] + 5.0 * x[1] * x[1]);
    let step = CoordinateControl::Scalar(1e-4);
    let result = trust_region(
        &mut objective,
        array![0.5, 0.5].view(),
        &bounds,
        &TrustRegionOptions {
            max_iterations: 1,
            gradient_step: step.clone(),
            hessian_step: step,
            ..Default::default()
        },
        None,
        None,
        None,
    )?;
    let record = &result.history[0];
    let gradient = record.gradient.as_ref().expect("retained gradient");
    assert!((gradient[0] - (2.0 * (0.5 - 1.0) + 1.5)).abs() < 1e-8);
    assert!((gradient[1] - (1.5 + 5.0)).abs() < 1e-8);
    // Start, 4 axial probes shared by the gradient and the Hessian, 4 mixed probes, 1 trial.
    assert_eq!(record.counts.objective, 10);
    assert_eq!((record.counts.gradient, record.counts.hessian), (1, 1));
    Ok(())
}

/// Protect against standalone central differences that evaluate an unweighted center value.
/// A one-sided stencil near a face and a probe-free Jacobian still evaluate the center.
#[test]
fn standalone_differences_evaluate_the_center_only_when_it_is_weighted() -> Result<()> {
    let step = CoordinateControl::Scalar(1e-5);
    let typical = CoordinateControl::Scalar(1.0);
    let calls = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        Ok(x[0] * x[0] + 3.0 * x[0] * x[1])
    };
    let interior = finite_difference_gradient(
        &mut objective,
        array![1.0, 2.0].view(),
        None,
        &step,
        &typical,
        None,
    )?;
    assert!((interior[0] - 8.0).abs() < 1e-6 && (interior[1] - 3.0).abs() < 1e-6);
    assert_eq!(calls.get(), 4);
    let face = PointBounds::new(array![1.0, -5.0], array![5.0, 5.0])?;
    let one_sided = finite_difference_gradient(
        &mut objective,
        array![1.0, 2.0].view(),
        Some(&face),
        &step,
        &typical,
        None,
    )?;
    assert!((one_sided[0] - 8.0).abs() < 1e-6);
    assert_eq!(calls.get(), 4 + 1 + 4);

    let vector_calls = Cell::new(0);
    let mut vector = |x: ArrayView1<'_, f64>| {
        vector_calls.set(vector_calls.get() + 1);
        Ok(array![x[0] * x[1], x[1]])
    };
    let jacobian = finite_difference_jacobian(
        &mut vector,
        array![1.0, 2.0].view(),
        None,
        &step,
        &typical,
        None,
    )?;
    assert_eq!(jacobian.dim(), (2, 2));
    assert!((jacobian[(0, 0)] - 2.0).abs() < 1e-6 && (jacobian[(1, 1)] - 1.0).abs() < 1e-6);
    assert_eq!(vector_calls.get(), 4);
    let fixed = PointBounds::new(array![1.0, 2.0], array![1.0, 2.0])?;
    let zero = finite_difference_jacobian(
        &mut vector,
        array![1.0, 2.0].view(),
        Some(&fixed),
        &step,
        &typical,
        None,
    )?;
    assert_eq!(
        zero,
        Array1::<f64>::zeros(4)
            .into_shape_with_order((2, 2))
            .expect("shape")
    );
    assert_eq!(vector_calls.get(), 5);
    Ok(())
}
