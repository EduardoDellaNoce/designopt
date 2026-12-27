//! Check bounded simplex against analytic solutions and two-phase solves.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearProgram, ProgramBounds, SimplexBasis, SimplexOptions, solve_linear_program,
};
use ndarray::{Array2, array};

/// The original solution of x + y = 4 assigns as much as possible to x.
fn allocation() -> LinearProgram {
    let bounds = ProgramBounds::new(array![0., 0.], array![3., 6.]).unwrap();
    let mut program = LinearProgram::new(array![-2., -1.], bounds).unwrap();
    program.constant = 1.;
    program.constraints.equality_matrix = array![[1., 1.]];
    program.constraints.equality_rhs = array![4.];
    program
}

/// A tighter lower bound on y requires x to enter by decreasing from its upper bound.
#[test]
fn upper_nonbasic_moves_down_without_phase_one() {
    let mut program = allocation();
    let parent = solve_linear_program(
        &program,
        &SimplexOptions {
            retain_history: false,
            retain_tableau: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(parent.success && parent.history.is_empty() && parent.tableau.is_none());
    assert_eq!(parent.basis.as_ref().unwrap().at_upper, [true, false]);
    program.bounds.lower[1] = 2.;
    let cold = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    let warm = solve_linear_program(
        &program,
        &SimplexOptions {
            warm_start: parent.basis,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(cold.success && warm.success, "{warm:#?}");
    assert_eq!(warm.phase_one_iterations, 0);
    assert_eq!(warm.n_iterations, 1);
    assert_eq!(warm.point, array![2., 2.]);
    assert!((cold.objective_value.unwrap() - warm.objective_value.unwrap()).abs() < 1e-10);
    assert!((warm.evidence.dual_lower_bound.unwrap() + 5.).abs() < 1e-10);
}

/// A variable can cross its opposite bound and require a second budgeted pivot.
#[test]
fn dual_pivots_obey_budget_and_absolute_history_numbering() {
    let bounds = ProgramBounds::new(array![0., 0., 0.], array![2., 5., 8.]).unwrap();
    let mut program = LinearProgram::new(array![1., 2., 0.], bounds).unwrap();
    program.constraints.equality_matrix = array![[1., 1., 1.]];
    program.constraints.equality_rhs = array![6.];
    let parent = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    program.bounds.upper[2] = 2.;
    let mut options = SimplexOptions {
        warm_start: parent.basis,
        max_iterations: 1,
        history_limit: Some(1),
        ..Default::default()
    };
    let limited = solve_linear_program(&program, &options).unwrap();
    assert_eq!(limited.status, OptimizationStatus::MaxIterations);
    assert_eq!(limited.feasible, Some(false));
    assert_eq!(limited.n_iterations, 1);
    assert!(limited.evidence.dual_lower_bound.is_none());
    options.max_iterations = 2;
    let warm = solve_linear_program(&program, &options).unwrap();
    assert!(warm.success, "{warm:#?}");
    assert_eq!(warm.point, array![2., 2., 2.]);
    assert_eq!(warm.history.len(), 1);
    assert_eq!(warm.history[0].iteration, 2);
    assert_eq!(
        warm.history[0].at_upper.as_ref().unwrap(),
        &[true, false, true]
    );
}

/// The final tableau must reproduce both original rows after a free variable split.
#[test]
fn final_tableau_uses_original_coordinates() {
    let bounds = ProgramBounds::new(array![f64::NEG_INFINITY, 2.], array![4., 7.]).unwrap();
    let mut program = LinearProgram::new(array![-1., -1.], bounds).unwrap();
    program.constraints.inequality_matrix = array![[2., 3.]];
    program.constraints.inequality_rhs = array![7.];
    program.constraints.equality_matrix = array![[3., 2.]];
    program.constraints.equality_rhs = array![1.];
    let parent = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    program.bounds.upper[1] = 3.;
    let child = solve_linear_program(
        &program,
        &SimplexOptions {
            warm_start: parent.basis.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert!((child.point[0] + 5. / 3.).abs() < 1e-10);
    let rows = array![[2., 3., 1., 0., 7.], [3., 2., 0., 1., 1.]];
    for result in [parent, child] {
        assert!(result.success, "{result:#?}");
        let basis = result.basis.unwrap();
        let columns = Array2::from_shape_fn((2, 2), |(i, j)| rows[(i, basis.columns[j])]);
        let residual = columns.dot(&result.tableau.unwrap()) - &rows;
        assert!(residual.iter().all(|v| v.abs() < 1e-12));
    }
}

/// A new inequality adds a slack before the zero slack of the redundant equality.
#[test]
fn appended_cut_keeps_redundant_equality() {
    let mut program = allocation();
    program.constraints.equality_matrix = array![[1., 1.], [2., 2.]];
    program.constraints.equality_rhs = array![4., 8.];
    let parent = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    program.constraints.inequality_matrix = array![[1., 0.]];
    program.constraints.inequality_rhs = array![1.];
    let child = solve_linear_program(
        &program,
        &SimplexOptions {
            warm_start: parent.basis,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        child.success && child.phase_one_iterations == 0,
        "{child:#?}"
    );
    assert_eq!(child.point, array![1., 3.]);
    assert_eq!(child.basis.unwrap().inequality_count, 1);
}

/// Fixing both variables above their required sum needs a checked contradiction.
#[test]
fn blocked_row_proves_infeasibility() {
    let mut program = allocation();
    let parent = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    program.bounds = ProgramBounds::new(array![3., 3.], array![3., 3.]).unwrap();
    let child = solve_linear_program(
        &program,
        &SimplexOptions {
            warm_start: parent.basis,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(child.status, OptimizationStatus::Infeasible);
    assert_eq!(child.feasible, Some(false));
    assert!(child.phase_one_objective.is_none());
    assert!((child.infeasibility_certificate.unwrap().contradiction - 2.).abs() < 1e-10);
}

/// Releasing a fixed variable can expose a large improvement despite a tiny unit cost.
#[test]
fn bound_changes_recheck_small_directional_costs() {
    let bounds = ProgramBounds::new(array![0., 0.], array![1., 0.]).unwrap();
    let mut program = LinearProgram::new(array![1., -1e-14], bounds).unwrap();
    let parent = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    let options = SimplexOptions {
        warm_start: parent.basis,
        ..Default::default()
    };
    program.bounds.upper[1] = 1e14;
    let finite = solve_linear_program(&program, &options).unwrap();
    assert!(finite.success && (finite.objective_value.unwrap() + 1.).abs() < 1e-10);
    program.bounds.upper[1] = f64::INFINITY;
    let unbounded = solve_linear_program(&program, &options).unwrap();
    assert_eq!(unbounded.status, OptimizationStatus::Unbounded);
    assert!(unbounded.unbounded_ray.is_some());
}

/// A cancelled pivot cannot displace the valid repair direction.
#[test]
fn tightening_a_free_coordinate_ignores_cancellation_noise() {
    let bounds = ProgramBounds::new(
        array![-5., -2., -4., f64::NEG_INFINITY],
        array![1., 4., 3., 3.],
    )
    .unwrap();
    let mut model = LinearProgram::new(array![-2., 3., -2., -1.], bounds).unwrap();
    model.constraints.inequality_matrix = array![
        [4., -2., 4., 2.],
        [3., 0., 3., -3.],
        [0., -3., 3., 2.],
        [-4., -3., -4., 0.]
    ];
    model.constraints.inequality_rhs = array![-16., -1., -8., 7.];
    model.constraints.equality_matrix = array![[2., 1., 2., 1.]];
    model.constraints.equality_rhs = array![-5.];
    let parent = solve_linear_program(&model, &SimplexOptions::default()).unwrap();
    assert!(parent.basis.is_some());
    model.bounds.upper[3] = -2.;
    let child = solve_linear_program(
        &model,
        &SimplexOptions {
            warm_start: parent.basis,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        child.success && (child.objective_value.unwrap() - 35. / 3.).abs() < 1e-10,
        "{child:?}"
    );
}

/// A zero-cost entering variable must clear the old objective row.
#[test]
fn a_zero_cost_basis_clears_stale_prices() {
    let mut model = LinearProgram::new(
        array![-3., 0.],
        ProgramBounds::new(array![0., 0.], array![2., 1.]).unwrap(),
    )
    .unwrap();
    model.constraints.inequality_matrix = array![[7., 11.]];
    model.constraints.inequality_rhs = array![7.];
    let parent = solve_linear_program(&model, &SimplexOptions::default()).unwrap();
    assert!(parent.basis.is_some());
    model.bounds.upper[0] = 0.;
    let child = solve_linear_program(
        &model,
        &SimplexOptions {
            warm_start: parent.basis,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        child.success && child.objective_value == Some(0.),
        "{child:?}"
    );
    assert_eq!(child.n_iterations, 1);
}

/// Even a small sign reversal can invalidate the saved upper bound.
#[test]
fn a_reversed_cost_releases_the_old_upper_bound() {
    let mut model = LinearProgram::new(
        array![-1.],
        ProgramBounds::new(array![0.], array![1.]).unwrap(),
    )
    .unwrap();
    let parent = solve_linear_program(&model, &SimplexOptions::default()).unwrap();
    assert!(parent.basis.is_some());
    model.linear[0] = 1e-14;
    let child = solve_linear_program(
        &model,
        &SimplexOptions {
            warm_start: parent.basis,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(child.success && child.point == array![0.], "{child:?}");
}

/// Malformed and dimensionally incompatible bases cannot index the new rows.
#[test]
fn invalid_basis_is_rejected() {
    let program = allocation();
    for columns in [vec![0, 0], vec![3], vec![]] {
        let options = SimplexOptions {
            warm_start: Some(SimplexBasis {
                columns,
                at_upper: vec![false, false],
                inequality_count: 0,
            }),
            ..Default::default()
        };
        let error = solve_linear_program(&program, &options).unwrap_err();
        assert!(error.to_string().contains("warm_start"));
    }
}
