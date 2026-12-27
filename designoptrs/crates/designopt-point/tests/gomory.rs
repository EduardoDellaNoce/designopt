//! Gomory cuts in the original integer coordinates of branch-and-bound nodes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::branch_and_bound::{BranchAndBoundOptions, Cuts, branch_and_bound};
use designopt_point::programming::{LinearProgram, ProgramBounds};
use ndarray::array;

/// The integer implication x + y <= 5 survives unequal bound widths and negative shifts.
#[test]
fn cut_reduces_the_tree_on_a_shifted_integer_lattice() -> Result<()> {
    let bounds = ProgramBounds::new(array![-3., -2.], array![4., 6.])?;
    let mut model = LinearProgram::new(array![-1., -1.], bounds)?;
    model.constraints.inequality_matrix = array![[3., 3.]];
    model.constraints.inequality_rhs = array![17.];
    model.integer_variables = vec![0, 1];

    let plain = branch_and_bound(&model, &BranchAndBoundOptions::default())?;
    let cut = branch_and_bound(
        &model,
        &BranchAndBoundOptions {
            cuts: Cuts::Gomory,
            history_limit: Some(0),
            ..Default::default()
        },
    )?;
    for result in [&plain, &cut] {
        assert_eq!(result.status, OptimizationStatus::Optimal);
        assert_eq!(result.objective_value, Some(-5.));
    }
    assert!(cut.n_iterations < plain.n_iterations);
    assert!(cut.history.is_empty());
    assert_eq!((plain.global_cuts, plain.local_cuts), (0, 0));
    assert_eq!((cut.global_cuts, cut.local_cuts), (1, 0));
    Ok(())
}

/// After a root cut and a split, a child can tighten a different variable.
#[test]
fn cut_limit_applies_anew_in_children() -> Result<()> {
    let bounds = ProgramBounds::new(array![0., 0., 0.], array![4., 4., 4.])?;
    let mut model = LinearProgram::new(array![-1., -1., -1.], bounds)?;
    model.constraints.inequality_matrix = array![[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]];
    model.constraints.inequality_rhs = array![5., 7., 9.];
    model.integer_variables = vec![0, 1, 2];

    let plain = branch_and_bound(&model, &BranchAndBoundOptions::default())?;
    let cut = branch_and_bound(
        &model,
        &BranchAndBoundOptions {
            cuts: Cuts::Gomory,
            cut_rounds: 1,
            ..Default::default()
        },
    )?;
    for result in [&plain, &cut] {
        assert_eq!(result.status, OptimizationStatus::Optimal);
        assert_eq!(result.objective_value, Some(-6.));
    }
    assert_eq!(cut.global_cuts, 1);
    assert!(cut.local_cuts > 0);
    let mut local = 0;
    for node in &cut.history {
        assert_eq!(node.global_cuts, usize::from(node.depth == 0));
        assert!(node.local_cuts <= usize::from(node.depth > 0));
        local += node.local_cuts;
    }
    assert_eq!(local, cut.local_cuts);
    Ok(())
}

/// A nearly tight rounded cut must not prevent verification of the original integer assignment.
#[test]
fn mixed_integer_cost_survives_rounding_one_third() -> Result<()> {
    let bounds = ProgramBounds::new(
        array![-4., -1., -1.5],
        array![4., f64::INFINITY, f64::INFINITY],
    )?;
    let mut model = LinearProgram::new(array![-1., 0., 0.], bounds)?;
    model.constraints.equality_matrix = array![[3., 1., 3.]];
    model.constraints.equality_rhs = array![0.];
    model.integer_variables = vec![0];

    let with_cut = BranchAndBoundOptions {
        cuts: Cuts::Gomory,
        ..Default::default()
    };
    for (options, expected) in [(BranchAndBoundOptions::default(), 0), (with_cut, 1)] {
        let result = branch_and_bound(&model, &options)?;
        assert_eq!(result.status, OptimizationStatus::Optimal);
        assert_eq!(result.objective_value, Some(-1.));
        assert_eq!(result.global_cuts, expected);
    }
    Ok(())
}
