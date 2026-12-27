//! Protect derivative-free bounded progress, explicit polling choices, and truthful mesh stops.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::{OptimizationStatus, PatternSearchOptions, pattern_search};
use ndarray::{ArrayView1, array};

/// Thinning keeps the first poll, stride multiples and the last poll until the cap removes older polls.
#[test]
fn history_limit_applies_to_the_thinned_polls() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    for (limit, expected) in [
        (None, vec![1, 3, 6, 8]),
        (Some(2), vec![6, 8]),
        (Some(1), vec![8]),
    ] {
        let result = pattern_search(
            &mut |_: ArrayView1<'_, f64>| Ok(1.0),
            array![0.0].view(),
            &bounds,
            &PatternSearchOptions {
                max_iterations: 8,
                history_stride: 3,
                history_limit: limit,
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxIterations);
        assert_eq!(result.n_iterations, 8);
        let polls: Vec<_> = result.history.iter().map(|poll| poll.iteration).collect();
        assert_eq!(polls, expected);
    }
    Ok(())
}

/// Locate a nonsmooth scalar minimum while keeping every model call inside the box.
#[test]
fn coordinate_polling_minimizes_a_bounded_absolute_value() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, 2.0], array![1.0, 2.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert!(x[0] >= -1.0 && x[0] <= 1.0 && x[1] == 2.0);
        Ok((x[0] - 0.35).abs())
    };
    let result = pattern_search(
        &mut objective,
        array![-0.8, 2.0].view(),
        &bounds,
        &PatternSearchOptions::default(),
        None,
    )?;
    assert!(result.success && result.feasible == Some(true));
    assert!((result.point[0] - 0.35).abs() < 3e-6);
    assert_eq!(result.point[1], 2.0);
    assert!(result.final_mesh_size <= 1e-6);
    assert_eq!(result.counts.objective, calls);
    assert_eq!(result.counts.gradient, 0);
    let last = result.history.last().expect("a complete poll was retained");
    assert!(last.poll_complete && !last.accepted);
    Ok(())
}

/// Complete polling ranks qualifying improvements once; first improvement has lower model cost.
#[test]
fn complete_poll_compares_all_qualified_candidates() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(1.1 * x[0] + 1.6 * x[1]);
    let options = PatternSearchOptions {
        max_iterations: 1,
        initial_mesh_size: 0.5,
        objective_tolerance: 1.0,
        ..Default::default()
    };
    let first = pattern_search(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &options,
        None,
    )?;
    let complete_options = PatternSearchOptions {
        complete_poll: true,
        ..options
    };
    let complete = pattern_search(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &complete_options,
        None,
    )?;
    assert_eq!(first.point, array![-1.0, 0.0]);
    assert_eq!(complete.point, array![0.0, -1.0]);
    assert_eq!(first.counts.objective, 2);
    assert_eq!(complete.counts.objective, 5);
    assert!(!first.success && !complete.success);
    assert!(complete.history[0].poll_complete);
    assert_eq!(
        complete.history[0]
            .poll_evaluations
            .iter()
            .filter(|trial| trial.accepted)
            .count(),
        1
    );
    Ok(())
}

/// A budget-truncated unsuccessful poll cannot shrink the mesh or claim convergence.
#[test]
fn incomplete_poll_budget_stop_preserves_the_mesh() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(0.0)
    };
    let options = PatternSearchOptions {
        max_evaluations: Some(2),
        complete_poll: true,
        mesh_tolerance: 0.09,
        ..Default::default()
    };
    let result = pattern_search(&mut objective, array![0.0].view(), &bounds, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.final_mesh_size, 0.1);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(calls, 2);
    assert_eq!(result.n_iterations, 1);
    assert!(!result.history[0].poll_complete);
    Ok(())
}

/// Poll-value reuse keeps the search path and skips repeated designs that clipping creates at a bound minimum.
#[test]
fn reused_poll_values_keep_the_path_and_skip_repeated_designs() -> Result<()> {
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    };
    use designopt_point::{ConstrainedPatternSearchOptions, pattern_search_with_constraints};
    let bounds = DesignBox::new(array![0.0, -1.0], array![1.0, 1.0])?;
    let mut results = Vec::new();
    for reuse in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + (x[1] - 0.3).powi(2));
        let options = PatternSearchOptions {
            reuse_poll_values: reuse,
            ..Default::default()
        };
        results.push(pattern_search(
            &mut objective,
            array![0.05, 0.0].view(),
            &bounds,
            &options,
            None,
        )?);
    }
    let (fresh, reused) = (&results[0], &results[1]);
    assert_eq!(fresh.status, OptimizationStatus::Converged);
    assert_eq!(reused.status, fresh.status);
    assert_eq!(reused.point, fresh.point);
    assert_eq!(reused.n_iterations, fresh.n_iterations);
    let saved: usize = reused
        .history
        .iter()
        .map(|record| record.n_reused_values)
        .sum();
    assert!(saved > 0);
    assert_eq!(reused.counts.objective + saved, fresh.counts.objective);

    let mut pairs = Vec::new();
    for reuse in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + (x[1] - 0.3).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[1] - 0.5], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
        pairs.push(pattern_search_with_constraints(
            &mut objective,
            array![0.05, 0.0].view(),
            &bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                skip_ruled_out_constraints: false,
                search: PatternSearchOptions {
                    reuse_poll_values: reuse,
                    ..Default::default()
                },
            },
            None,
        )?);
    }
    let (fresh, reused) = (&pairs[0], &pairs[1]);
    assert_eq!(reused.status, fresh.status);
    assert_eq!(reused.point, fresh.point);
    let saved: usize = reused
        .history
        .iter()
        .map(|record| record.n_reused_values)
        .sum();
    assert!(saved > 0);
    assert_eq!(reused.counts.objective + saved, fresh.counts.objective);
    assert_eq!(reused.counts.constraints + saved, fresh.counts.constraints);
    Ok(())
}
