//! Protect mirrored geometric simplex progress, initialization/shrink budgets, and rank-loss repair.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::OptimizationStatus;
use designopt_point::nelder_mead::{NelderMeadOperation, NelderMeadOptions, nelder_mead};
use ndarray::{ArrayView1, array};

/// Mirrored normalized vertices locate an interior quadratic minimum without moving a fixed coordinate.
#[test]
fn mirrored_simplex_converges_inside_a_box_with_a_fixed_coordinate() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0, 2.0], array![1.0, 1.0, 2.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert!(x[0] >= -1.0 && x[0] <= 1.0 && x[1] >= -1.0 && x[1] <= 1.0 && x[2] == 2.0);
        Ok((x[0] - 0.3).powi(2) + 2.0 * (x[1] + 0.4).powi(2))
    };
    let result = nelder_mead(
        &mut objective,
        array![1.0, 0.8, 2.0].view(),
        &bounds,
        &Default::default(),
        None,
    )?;
    assert!(
        result.success && result.feasible,
        "{:?}: {}",
        result.status,
        result.message
    );
    assert!((result.point[0] - 0.3).abs() < 2e-6);
    assert!((result.point[1] + 0.4).abs() < 2e-6);
    assert_eq!(result.point[2], 2.0);
    assert_eq!(result.counts.objective, calls);
    assert_eq!(result.free_coordinates, vec![0, 1]);
    assert!(
        result
            .simplex_diameter
            .is_some_and(|diameter| diameter <= 1e-7)
    );
    assert!(
        result
            .objective_spread
            .is_some_and(|spread| spread <= 1e-10)
    );
    Ok(())
}

/// Incomplete and zero-budget initialization preserve truthful best values and sample-major shapes.
#[test]
fn initialization_budget_returns_its_best_evaluated_vertex() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(-x[0] - x[1])
    };
    let options = NelderMeadOptions {
        max_evaluations: Some(2),
        ..Default::default()
    };
    let result = nelder_mead(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.point, array![0.05, 0.0]);
    assert_eq!(result.objective_value, Some(-0.05));
    assert_eq!(
        result.simplex.as_ref().expect("simplex retained").dim(),
        (2, 2)
    );
    let options = NelderMeadOptions {
        max_evaluations: Some(0),
        ..Default::default()
    };
    let empty = nelder_mead(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &options,
        None,
    )?;
    assert_eq!(empty.objective_value, None);
    assert_eq!(empty.initial_objective_value, None);
    assert_eq!(
        empty
            .simplex
            .as_ref()
            .expect("empty simplex retained")
            .dim(),
        (0, 2)
    );
    assert_eq!(empty.counts.objective, 0);
    assert_eq!(calls, 2);
    Ok(())
}

/// A budget-limited shrink retains evaluated updates and never turns flat scalar spread into success.
#[test]
fn partial_shrink_budget_retains_complete_evaluation_evidence() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(0.0)
    };
    let options = NelderMeadOptions {
        max_evaluations: Some(6),
        ..Default::default()
    };
    let result = nelder_mead(
        &mut objective,
        array![0.5, 0.5].view(),
        &bounds,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 6);
    assert_eq!(calls, 6);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(
        result.history[0].operation,
        NelderMeadOperation::PartialShrink
    );
    assert_eq!(result.history[0].trial_evaluations.len(), 3);
    assert!(
        result
            .simplex_diameter
            .is_some_and(|diameter| diameter > 1e-7)
    );
    assert_eq!(result.objective_spread, Some(0.0));
    Ok(())
}

/// Rank-loss repair restores coordinate exploration on a flat optimum face before geometric convergence.
#[test]
fn degenerate_simplex_rebuilds_inward_coordinate_vertices() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let options = NelderMeadOptions {
        max_iterations: 120,
        point_tolerance: 1e-10,
        ..Default::default()
    };
    let result = nelder_mead(
        &mut objective,
        array![1.0, 0.5].view(),
        &bounds,
        &options,
        None,
    )?;
    assert!(result.feasible);
    assert_eq!(result.point[0], 1.0);
    assert!(
        result
            .history
            .iter()
            .any(|record| record.operation == NelderMeadOperation::Rebuild)
    );
    assert!(
        result
            .history
            .iter()
            .flat_map(|record| &record.trial_evaluations)
            .all(|trial| trial.point.iter().all(|x| *x >= 0.0 && *x <= 1.0))
    );
    Ok(())
}
