//! Protect bounded derivative formulas and standalone line-selection evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::differentiation::CoordinateControl;
use designopt_point::differentiation::finite_difference_jacobian;
use designopt_point::differentiation::{finite_difference_gradient, finite_difference_hessian};
use designopt_point::line_search::{
    BacktrackingOptions, GoldenSectionOptions, backtracking_search, golden_section_search,
};
use ndarray::{ArrayView1, array};

/// A zero-length golden search retains its actual mechanism and interval without new model work.
#[test]
fn zero_length_search_retains_a_zero_interval_and_known_scalar() -> Result<()> {
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(7.0)
    };
    for (direction, maximum) in [(0.0, 10.0), (1.0, 0.0)] {
        let result = golden_section_search(
            &mut objective,
            array![2.0].view(),
            array![direction].view(),
            maximum,
            None,
            &GoldenSectionOptions::default(),
            Some(7.0),
        )?;
        assert!(!result.converged);
        assert_eq!(result.step_size, 0.0);
        assert_eq!(result.history.len(), 1);
        let record = &result.history[0];
        assert_eq!(record.phase.as_str(), "zero_length");
        assert_eq!(record.working_interval, (0.0, 0.0));
        assert_eq!(record.objective_value, Some(7.0));
        assert_eq!(result.n_evaluations, 0);
    }
    assert_eq!(calls, 0);
    Ok(())
}

/// Vector stencils preserve response-row order, bounded endpoint probes, and fixed-coordinate zeros.
#[test]
fn vector_jacobian_respects_output_dimensions_bounds_and_known_center() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, -1.0, 2.0], array![2.0, 1.0, 2.0])?;
    let point = array![0.0, 1.0, 2.0];
    let center = array![3.0, 0.0];
    let mut calls = 0;
    let mut vector = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert!(x[0] >= 0.0 && x[0] <= 2.0 && x[1] >= -1.0 && x[1] <= 1.0 && x[2] == 2.0);
        Ok(array![x[0].powi(2) + 3.0 * x[1], x[0] * x[1]])
    };
    let jacobian = finite_difference_jacobian(
        &mut vector,
        point.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(f64::EPSILON.sqrt()),
        &CoordinateControl::Scalar(1.0),
        Some(center.view()),
    )?;
    let expected = array![[0.0, 3.0, 0.0], [1.0, 0.0, 0.0]];
    assert_eq!(jacobian.dim(), (2, 3));
    assert_eq!(calls, 4);
    for i in 0..2 {
        for j in 0..3 {
            assert!((jacobian[(i, j)] - expected[(i, j)]).abs() < 1e-6);
        }
    }

    let mut changing = |x: ArrayView1<'_, f64>| {
        if x[0] == 0.0 {
            Ok(array![0.0])
        } else {
            Ok(array![0.0, 0.0])
        }
    };
    let invalid = finite_difference_jacobian(
        &mut changing,
        point.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(f64::EPSILON.sqrt()),
        &CoordinateControl::Scalar(1.0),
        None,
    );
    assert!(matches!(
        invalid,
        Err(designopt_core::DesignOptError::Evaluation(_))
    ));
    let mut empty = |_x: ArrayView1<'_, f64>| Ok(ndarray::Array1::<f64>::zeros(0));
    let empty_matrix = finite_difference_jacobian(
        &mut empty,
        point.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(f64::EPSILON.sqrt()),
        &CoordinateControl::Scalar(1.0),
        None,
    )?;
    assert_eq!(empty_matrix.dim(), (0, 3));
    Ok(())
}

/// Bounded one-sided and mixed Hessian stencils recover quadratic derivatives without leaving the box.
#[test]
fn bounded_stencils_recover_gradient_hessian_and_fixed_coordinate_zeros() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, -1.0, 2.0], array![2.0, 1.0, 2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        assert!(x[0] >= 0.0 && x[0] <= 2.0 && x[1] >= -1.0 && x[1] <= 1.0 && x[2] == 2.0);
        Ok(x[0] * x[0] + 3.0 * x[0] * x[1] + 2.0 * x[1] * x[1])
    };
    let point = array![0.0, 1.0, 2.0];
    let gradient = finite_difference_gradient(
        &mut objective,
        point.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(f64::EPSILON.sqrt()),
        &CoordinateControl::Scalar(1.0),
        Some(2.0),
    )?;
    let hessian = finite_difference_hessian(
        &mut objective,
        point.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(f64::EPSILON.cbrt()),
        &CoordinateControl::Scalar(1.0),
        Some(2.0),
    )?;
    for i in 0..3 {
        assert!((gradient[i] - array![3.0, 4.0, 0.0][i]).abs() < 1e-6);
    }
    let expected = array![[2.0, 3.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (hessian[(i, j)] - expected[(i, j)]).abs() < 5e-4,
                "{hessian:?}"
            );
        }
    }
    Ok(())
}

/// Golden-section refinement finds an interior quadratic minimum and a decreasing endpoint minimum.
#[test]
fn golden_section_selects_interior_and_endpoint_minima() -> Result<()> {
    let mut calls = 0;
    let mut quadratic = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok((x[0] - 2.0).powi(2))
    };
    let result = golden_section_search(
        &mut quadratic,
        array![0.0].view(),
        array![1.0].view(),
        5.0,
        None,
        &GoldenSectionOptions::default(),
        Some(4.0),
    )?;
    assert!(result.converged);
    assert!((result.step_size - 2.0).abs() < 1e-8);
    assert_eq!(result.n_evaluations, calls);
    let mut decreasing = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let endpoint = golden_section_search(
        &mut decreasing,
        array![0.0].view(),
        array![1.0].view(),
        3.0,
        None,
        &GoldenSectionOptions::default(),
        None,
    )?;
    assert!(endpoint.converged);
    assert_eq!(endpoint.step_size, 3.0);
    assert_eq!(endpoint.objective_value, Some(-3.0));
    Ok(())
}

/// Armijo failure returns zero while preserving its evaluated rejected trial and exact callback count.
#[test]
fn backtracking_failure_keeps_rejected_evidence_without_acceptance() -> Result<()> {
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(50.0 * x[0].powi(2))
    };
    let options = BacktrackingOptions {
        max_iterations: 1,
        ..Default::default()
    };
    let result = backtracking_search(
        &mut objective,
        array![1.0].view(),
        array![-100.0].view(),
        1.0,
        None,
        Some(-10000.0),
        &options,
        None,
    )?;
    assert!(!result.converged);
    assert_eq!(result.step_size, 0.0);
    assert_eq!(result.point, array![1.0]);
    assert_eq!(result.n_evaluations, 2);
    assert_eq!(calls, 2);
    assert_eq!(result.history.len(), 2);
    assert!(
        result.history[1]
            .objective_value
            .is_some_and(|value| value > 50.0)
    );
    Ok(())
}

/// Protects against a regression where a parabola fits a rejection placeholder.
/// A placeholder has no curvature, so the search takes the best sample of its final bracket.
#[test]
fn golden_section_takes_the_best_sample_beside_a_rejection_placeholder() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| {
        Ok(if x[0] <= 0.35 {
            (x[0] - 0.3).powi(2)
        } else {
            1e110
        })
    };
    let options = GoldenSectionOptions {
        sectioning_relative_tolerance: 0.7,
        ..Default::default()
    };
    let result = golden_section_search(
        &mut objective,
        array![0.0].view(),
        array![1.0].view(),
        1.0,
        None,
        &options,
        None,
    )?;
    assert!(result.converged);
    assert!((result.step_size - 0.309).abs() < 1e-3);
    Ok(())
}
