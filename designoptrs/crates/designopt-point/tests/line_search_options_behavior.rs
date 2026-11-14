//! Protect the optional line-search policies and the reuse of sampled line values.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::Result;
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::line_search::{
    BacktrackingOptions, GoldenSectionOptions, backtracking_search, golden_section_search,
};
use designopt_point::{
    LimitedMemoryBfgsOptions, OptimizationStatus, PointBounds, limited_memory_bfgs,
};
use ndarray::{ArrayView1, array};

/// Protect against a golden-section search that calls the objective again at a sampled step.
/// A decreasing line ends at its maximum step, which the bracketing already sampled.
#[test]
fn golden_section_does_not_evaluate_a_sampled_step_twice() -> Result<()> {
    let steps = RefCell::new(Vec::new());
    let mut decreasing = |x: ArrayView1<'_, f64>| {
        steps.borrow_mut().push(x[0]);
        Ok(-x[0])
    };
    let result = golden_section_search(
        &mut decreasing,
        array![0.0].view(),
        array![1.0].view(),
        3.0,
        None,
        &GoldenSectionOptions::default(),
        Some(0.0),
    )?;
    assert!(result.converged);
    assert_eq!(result.step_size, 3.0);
    assert_eq!(result.objective_value, Some(-3.0));
    let steps = steps.into_inner();
    assert_eq!(result.n_evaluations, steps.len());
    for (index, step) in steps.iter().enumerate() {
        assert!(!steps[..index].contains(step), "{steps:?}");
    }
    let last = result.history.last().expect("final record");
    assert_eq!(last.phase.as_str(), "quadratic_interpolation");
    assert_eq!(last.objective_value, Some(-3.0));
    assert_eq!(result.last_trial_step, 3.0);
    Ok(())
}

/// Protect against three-point sectioning that loses the bracketed minimum.
#[test]
fn bracket_middle_sectioning_finds_the_bracketed_minimum() -> Result<()> {
    for target in [0.3, 2.0, 4.6] {
        let mut quadratic = |x: ArrayView1<'_, f64>| Ok((x[0] - target).powi(2) + 0.5 * x[0]);
        let result = golden_section_search(
            &mut quadratic,
            array![0.0].view(),
            array![1.0].view(),
            5.0,
            None,
            &GoldenSectionOptions {
                reuse_bracket_middle: true,
                ..Default::default()
            },
            None,
        )?;
        // The minimizer of (x - target)^2 + 0.5 x is target - 0.25, and the final parabola is exact.
        assert!(result.converged, "{target}");
        assert!(
            (result.step_size - (target - 0.25)).abs() < 1e-8,
            "{target}: {}",
            result.step_size
        );
    }
    Ok(())
}

/// Protect against a line slope estimate that still differences the full gradient.
#[test]
fn line_slope_estimate_uses_two_probes_along_the_direction() -> Result<()> {
    let calls = RefCell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| {
        *calls.borrow_mut() += 1;
        Ok(x.iter()
            .enumerate()
            .map(|(i, v)| (i as f64 + 1.0) * v * v)
            .sum::<f64>())
    };
    let start = array![1.0, -1.0, 0.5, 2.0, -0.5];
    let direction = -&array![2.0, -4.0, 3.0, 16.0, -5.0];
    let value = 1.0 + 2.0 + 0.75 + 16.0 + 1.25;
    let result = backtracking_search(
        &mut objective,
        start.view(),
        direction.view(),
        f64::INFINITY,
        None,
        None,
        &BacktrackingOptions {
            line_slope_estimate: true,
            ..Default::default()
        },
        Some(value),
    )?;
    assert!(result.converged);
    let trials = result.history.len() - 1;
    assert_eq!(*calls.borrow(), 2 + trials);
    assert_eq!(result.n_evaluations, 2 + trials);
    Ok(())
}

/// Protect against adaptive first trials that lose convergence or keep the long bracketing.
/// Steps near 5e-5 need many halvings from the fixed first trial 1.
#[test]
fn adaptive_first_trials_save_bracketing_rows_and_still_converge() -> Result<()> {
    let bounds = PointBounds::unbounded(2)?;
    let mut rows = Vec::new();
    for adaptive in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(1e4 * (x[0] * x[0] + 2.0 * x[1] * x[1]));
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2e4 * x[0], 4e4 * x[1]]);
        let result = steepest_descent(
            &mut objective,
            array![1.0, 1.0].view(),
            &bounds,
            &LocalOptions {
                adaptive_initial_step: adaptive,
                objective_tolerance: 0.0,
                max_iterations: 500,
                ..Default::default()
            },
            GradientCallbacks {
                gradient: Some(&mut gradient),
                ..Default::default()
            },
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged, "{adaptive}");
        rows.push(result.counts.objective);
    }
    assert!(rows[1] < rows[0], "{rows:?}");

    let mut lbfgs_rows = Vec::new();
    for adaptive in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(1e4 * (x[0] * x[0] + 2.0 * x[1] * x[1]));
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2e4 * x[0], 4e4 * x[1]]);
        let result = limited_memory_bfgs(
            &mut objective,
            array![1.0, 1.0].view(),
            &bounds,
            &LimitedMemoryBfgsOptions {
                adaptive_initial_step: adaptive,
                ..Default::default()
            },
            Some(&mut gradient),
            None,
        )?;
        assert!(result.success, "{adaptive}: {:?}", result.status);
        lbfgs_rows.push(result.counts.objective);
    }
    assert!(lbfgs_rows[1] < lbfgs_rows[0], "{lbfgs_rows:?}");
    Ok(())
}
