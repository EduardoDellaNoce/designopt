//! Protect the cost reuse of the start and proposal checks of a family assignment solve.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_sso::family::{
    AssignmentScheme, FamilyGeometry, FamilyOptimizationOptions, FamilyOptimizationResult,
    optimize_product_family,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Solve one shared-design assignment of two unit boxes and count the cost and constraint calls.
///
/// Input: the value of `reuse_evaluated_costs`. Output: the family result, the number of cost calls,
/// and the number of physical constraint calls. The cost `(x - 0.3)^2` has its minimum inside the
/// physical constraint `0.1 - x <= 0`, so the default native SQP search moves from the start 0.5 to
/// 0.3, and both checks accept their design.
fn solve_shared_design(reuse: bool) -> Result<(FamilyOptimizationResult, usize, usize)> {
    let boxes = [
        DesignBox::new(array![0.0], array![1.0])?,
        DesignBox::new(array![0.0], array![1.0])?,
    ];
    let options = FamilyOptimizationOptions {
        reuse_evaluated_costs: reuse,
        ..Default::default()
    };
    let mut cost_calls = 0_usize;
    let mut constraint_calls = 0_usize;
    let mut constraint = |design: ArrayView1<'_, f64>| {
        constraint_calls += 1;
        Ok(vec![0.1 - design[0]])
    };
    let result = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        Some(&[AssignmentScheme::new(vec![0, 0])?]),
        &options,
        &mut ChaCha8Rng::seed_from_u64(3),
        |design, _| {
            cost_calls += 1;
            Ok((design[0] - 0.3).powi(2))
        },
        Some(&mut constraint),
        None,
    )?;
    Ok((result, cost_calls, constraint_calls))
}

/// The checks that take stored costs keep the checked design and save the two check cost calls.
///
/// The SQP search evaluates the cost at its start and at its final design, so both checks find their
/// cost in the memo of the solve. The feasibility test still calls the physical constraint again, so
/// the constraint calls do not change. The check requests still count, so the evaluations do not change.
/// Regression: a check that takes a stored cost changes the checked design, the cost, the evidence,
/// the termination, or the evaluation count, or it skips the fresh physical constraint call.
#[test]
fn reused_check_costs_keep_the_checked_design_and_save_two_cost_calls() -> Result<()> {
    let (reused, reused_costs, reused_constraints) = solve_shared_design(true)?;
    let (fresh, fresh_costs, fresh_constraints) = solve_shared_design(false)?;
    let reused_best = reused.best.expect("the reused checks keep a design");
    let fresh_best = fresh.best.expect("the fresh checks keep a design");
    assert_eq!(reused_best.design, fresh_best.design);
    assert_eq!(reused_best.cost, fresh_best.cost);
    assert_eq!(reused_best.termination, fresh_best.termination);
    assert_eq!(reused_best.evidence.source, fresh_best.evidence.source);
    assert_eq!(
        reused_best
            .continuous
            .as_ref()
            .map(|search| search.evaluations),
        fresh_best
            .continuous
            .as_ref()
            .map(|search| search.evaluations)
    );
    assert_eq!(fresh_costs, reused_costs + 2);
    assert_eq!(reused_constraints, fresh_constraints);
    assert_eq!(reused.diagnostics.objective_evaluations, reused_costs);
    assert_eq!(fresh.diagnostics.objective_evaluations, fresh_costs);
    Ok(())
}
