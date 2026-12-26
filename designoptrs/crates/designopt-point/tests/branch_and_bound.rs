//! Check branch-and-bound on enumerable programs, interrupted trees and nearly tied rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::branch_and_bound::{
    BranchAndBoundOptions, Branching, NodeSelection, branch_and_bound,
    branch_and_bound_with_progress,
};
use designopt_point::programming::{LinearProgram, ProgramBounds};
use ndarray::{Array1, Array2, array};

fn knapsack() -> Result<LinearProgram> {
    let bounds = ProgramBounds::new(array![0., 0.], array![1., 1.])?;
    let mut model = LinearProgram::new(array![-3., -2.], bounds)?;
    model.constraints.inequality_matrix = array![[2., 2.]];
    model.constraints.inequality_rhs = array![3.];
    model.integer_variables = vec![0, 1];
    Ok(model)
}

/// Both search policies must cover the best feasible subset.
#[test]
fn knapsack_matches_enumeration() -> Result<()> {
    let reference = [(0, 0), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .filter(|&(x, y)| 2 * x + 2 * y <= 3)
        .map(|(x, y)| -3 * x - 2 * y)
        .min()
        .unwrap();
    for options in [
        BranchAndBoundOptions::default(),
        BranchAndBoundOptions {
            node_selection: NodeSelection::DepthFirst,
            branching: Branching::PseudoCosts,
            ..Default::default()
        },
    ] {
        let result = branch_and_bound(&knapsack()?, &options)?;
        assert_eq!(result.status, OptimizationStatus::Optimal);
        assert_eq!(result.objective_value, Some(f64::from(reference)));
        assert_eq!(result.lower_bound, result.objective_value);
        assert_eq!(result.absolute_gap, Some(0.));
        assert!(result.counts.subproblems > result.n_iterations);
    }
    Ok(())
}

/// Redundant assignment equalities must preserve both feasibility and optimality.
#[test]
fn assignment_matches_permutations() -> Result<()> {
    let costs = array![[4., 1., 3.], [2., 0., 5.], [3., 2., 2.]];
    let reference = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ]
    .into_iter()
    .map(|order| {
        order
            .into_iter()
            .enumerate()
            .map(|(i, j)| costs[[i, j]])
            .sum::<f64>()
    })
    .fold(f64::INFINITY, f64::min);
    let bounds = ProgramBounds::new(Array1::zeros(9), Array1::ones(9))?;
    let mut model = LinearProgram::new(Array1::from_iter(costs.iter().copied()), bounds)?;
    model.constant = 7.;
    model.integer_variables = (0..9).collect();
    model.constraints.equality_matrix =
        Array2::from_shape_fn(
            (6, 9),
            |(i, j)| {
                if i == j / 3 || i == 3 + j % 3 { 1. } else { 0. }
            },
        );
    model.constraints.equality_rhs = Array1::ones(6);
    let result = branch_and_bound(&model, &Default::default())?;
    assert!(result.success);
    assert_eq!(result.objective_value, Some(reference + model.constant));
    assert_eq!(
        model.constraints.equality_matrix.dot(&result.point),
        model.constraints.equality_rhs
    );
    Ok(())
}

/// A feasible root with 2x = 1 needs a certificate on each side of the split.
#[test]
fn integer_infeasibility_needs_both_leaf_certificates() -> Result<()> {
    let mut model = LinearProgram::new(array![1.], ProgramBounds::new(array![0.], array![1.])?)?;
    model.integer_variables = vec![0];
    model.constraints.equality_matrix = array![[2.]];
    model.constraints.equality_rhs = array![1.];
    let result = branch_and_bound(&model, &Default::default())?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert_eq!(result.feasible, Some(false));
    assert_eq!((result.infeasible_leaves, result.open_nodes), (2, 0));
    assert_eq!((result.absolute_gap, result.relative_gap), (None, None));
    Ok(())
}

/// Fixing x at 1 moves the continuous variable to 0.125 and leaves an open gap.
#[test]
fn node_limit_keeps_the_reoptimized_incumbent() -> Result<()> {
    let bounds = ProgramBounds::new(array![0., 0.], array![2., 2.])?;
    let mut model = LinearProgram::new(array![0., 1.], bounds)?;
    model.integer_variables = vec![0];
    model.constraints.equality_matrix = array![[1., 1.]];
    model.constraints.equality_rhs = array![1.125];
    let options = BranchAndBoundOptions {
        integrality_tolerance: 0.2,
        max_nodes: 1,
        ..Default::default()
    };
    let result = branch_and_bound(&model, &options)?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(!result.success);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.point, array![1., 0.125]);
    assert_eq!(
        (result.lower_bound, result.absolute_gap),
        (Some(0.), Some(0.125))
    );
    assert_eq!(result.open_nodes, 2);
    Ok(())
}

/// A pivot limit cannot certify an integer optimum or an empty node.
#[test]
fn failed_relaxation_keeps_an_open_leaf() -> Result<()> {
    let options = BranchAndBoundOptions {
        max_pivots: 0,
        ..Default::default()
    };
    let result = branch_and_bound(&knapsack()?, &options)?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!((result.open_nodes, result.unresolved_nodes), (1, 1));
    assert_eq!(result.infeasible_leaves, 0);
    assert!(result.lower_bound.is_none());
    Ok(())
}

/// A disabled history must still deliver each node to the stop callback.
#[test]
fn progress_can_stop_without_history() -> Result<()> {
    let options = BranchAndBoundOptions {
        history_limit: Some(0),
        ..Default::default()
    };
    let mut visits = 0;
    let result = branch_and_bound_with_progress(
        &knapsack()?,
        &options,
        Some(&mut |record| {
            visits += 1;
            assert_eq!(record.iteration, visits);
            record.incumbent.is_some()
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty() && result.feasible == Some(true));
    assert_eq!(result.n_iterations, visits);
    Ok(())
}

/// At x = 2, the two nearly active rows differ by 2^-52. Only the higher endpoint is feasible.
#[test]
fn nearly_tied_rows_preserve_the_stronger_bound() -> Result<()> {
    let bounds = ProgramBounds::new(array![0., f64::NEG_INFINITY], array![3., f64::INFINITY])?;
    let mut model = LinearProgram::new(array![0., 1.], bounds)?;
    model.integer_variables = vec![0];
    model.constraints.inequality_matrix =
        array![[-2.2, -1.], [3.8, -1.], [-0.20000000000000018, -1.]];
    model.constraints.inequality_rhs = array![-1.2100000000000002, 7.79, -0.2100000000000002];
    let endpoint =
        2. * model.constraints.inequality_matrix[[2, 0]] - model.constraints.inequality_rhs[2];
    let result = branch_and_bound(&model, &Default::default())?;
    assert_eq!(result.status, OptimizationStatus::Optimal);
    assert_eq!(result.point, array![2., endpoint]);
    assert_eq!(result.objective_value, Some(endpoint));
    assert!(result.lower_bound.is_some_and(|lower| lower <= endpoint));
    Ok(())
}

/// The equality fixes x to 2^53 + 1, which cannot be represented in f64.
#[test]
fn rounding_cannot_certify_a_different_integer() -> Result<()> {
    let limit = 2.0_f64.powi(53);
    let bounds = ProgramBounds::new(array![0., limit - 1.], array![2. * limit, limit - 1.])?;
    let mut model = LinearProgram::new(array![1., 0.], bounds)?;
    model.constant = -limit;
    model.integer_variables = vec![0];
    model.constraints.equality_matrix = array![[1., 1.]];
    model.constraints.equality_rhs = array![2. * limit];
    let result = branch_and_bound(&model, &Default::default())?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(result.feasible.is_none() && !result.success);
    assert_eq!(result.unresolved_nodes, 1);
    Ok(())
}

/// A decreasing free coordinate proves unboundedness only with a checked integer origin.
#[test]
fn improving_ray_needs_an_integer_origin() -> Result<()> {
    let bounds = ProgramBounds::new(array![0., 0.], array![1., f64::INFINITY])?;
    let mut model = LinearProgram::new(array![0., -1.], bounds)?;
    model.integer_variables = vec![0];
    model.constraints.equality_matrix = array![[1., 0.]];
    for (rhs, expected) in [
        (0., OptimizationStatus::Unbounded),
        (0.5, OptimizationStatus::DualInfeasible),
    ] {
        model.constraints.equality_rhs = array![rhs];
        let result = branch_and_bound(&model, &Default::default())?;
        assert_eq!(result.status, expected);
        assert!(result.improving_ray.is_some() && !result.success);
    }
    Ok(())
}

/// Rounding half-integer ties would conflate two assignments.
#[test]
fn invalid_tolerance_names_the_field() {
    let options = BranchAndBoundOptions {
        integrality_tolerance: 0.5,
        ..Default::default()
    };
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("integrality_tolerance")
    );
}
