//! Conic optimization, certificate and stopping behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::OptimizationStatus;
use designopt_point::conic_interior_point::{
    ConicInteriorPointOptions, solve_conic_program, solve_conic_program_with_progress,
};
use designopt_point::conic_program::{
    ConicProgram, NonnegativeCone, PositiveSemidefiniteCone, SecondOrderCone,
};
use ndarray::{Array1, Array2, array};

/// Enclose an acute triangle. Its circumcenter lies inside the triangle.
fn ball() -> ConicProgram {
    ConicProgram::new(
        array![1., 0., 0.],
        Array2::zeros((0, 3)),
        Array1::zeros(0),
        Array2::from_shape_fn((9, 3), |(i, j)| -f64::from(i % 3 == j)),
        array![0., 0., 0., 0., -6., 0., 0., -3., -4.],
        vec![SecondOrderCone::new(3).unwrap().into(); 3],
    )
    .unwrap()
}

#[test]
fn minimum_enclosing_ball() {
    let model = ball();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::Optimal,
        "{}",
        result.message
    );
    assert!(result.feasible && result.success);
    assert!(
        (&result.point - array![3.125, 3., 0.875])
            .iter()
            .all(|v| v.abs() < 1e-7)
    );
    assert!(result.dual_lower_bound.unwrap() <= 3.125 && result.objective_value >= 3.125);
    assert!(result.duality_gap.unwrap() < 1e-8);
    assert_eq!(result.n_iterations, result.counts.subproblems);
    assert!(result.elapsed_seconds >= 0.);
}

#[test]
fn portfolio_uses_full_budget_and_risk_allowance() {
    let model = ConicProgram::new(
        array![-1., -2.],
        array![[1., 1.]],
        array![1.],
        array![[0., 0.], [-1., 0.], [0., -1.], [-1., 0.], [0., -1.]],
        array![0.625_f64.sqrt(), 0., 0., 0., 0.],
        vec![
            SecondOrderCone::new(3).unwrap().into(),
            NonnegativeCone::new(2).unwrap().into(),
        ],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::Optimal,
        "{}",
        result.message
    );
    assert!(
        (&result.point - array![0.25, 0.75])
            .iter()
            .all(|v| v.abs() < 1e-8)
    );
    let balance = model.c()
        + model.g().t().dot(&result.cone_multipliers)
        + model.a().t().dot(&result.equality_multipliers);
    assert!(balance.iter().all(|v| v.abs() < 1e-9));
}

#[test]
fn lovasz_theta_of_five_cycle() {
    let cone = PositiveSemidefiniteCone::new(5).unwrap();
    let size = cone.dimension();
    let mut equalities = Array2::zeros((6, size));
    equalities
        .row_mut(0)
        .assign(&cone.pack(Array2::eye(5).view()).unwrap());
    // Each edge of the cycle fixes one symmetric off-diagonal entry to zero.
    for i in 0..5 {
        let j = (i + 1) % 5;
        let mut edge = Array2::zeros((5, 5));
        edge[(i, j)] = 0.5;
        edge[(j, i)] = 0.5;
        equalities
            .row_mut(i + 1)
            .assign(&cone.pack(edge.view()).unwrap());
    }
    let model = ConicProgram::new(
        -cone.pack(Array2::ones((5, 5)).view()).unwrap(),
        equalities,
        array![1., 0., 0., 0., 0., 0.],
        -Array2::<f64>::eye(size),
        Array1::zeros(size),
        vec![cone.into()],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::Optimal,
        "{}",
        result.message
    );
    assert!((result.objective_value + 5.0_f64.sqrt()).abs() < 1e-8);
    assert!(
        (model.a().dot(&result.point) - model.b())
            .iter()
            .all(|v| v.abs() < 1e-9)
    );
}

#[test]
fn impossible_constant_block_has_signed_separating_multipliers() {
    let model = ConicProgram::new(
        array![0.],
        Array2::zeros((0, 1)),
        Array1::zeros(0),
        Array2::zeros((3, 1)),
        array![0., 3., 4.],
        vec![SecondOrderCone::new(3).unwrap().into()],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!(!result.success && !result.feasible);
    let proof = result.infeasibility_certificate.unwrap();
    let z = proof.cone_multipliers;
    assert!(z[0] >= z[1].hypot(z[2]));
    assert!(proof.contradiction > 0.0 && model.h().dot(&z) < 0.0);
}

#[test]
fn only_a_verified_origin_allows_unboundedness() {
    // When the second diagonal is zero, a nonzero off-diagonal is impossible.
    // The direction of increasing first diagonal stays a dual infeasibility ray.
    for off_diagonal in [0., 1e-8] {
        let model = ConicProgram::new(
            array![-1.],
            Array2::zeros((0, 1)),
            Array1::zeros(0),
            array![[-1.], [0.], [0.]],
            array![0., off_diagonal, 0.],
            vec![PositiveSemidefiniteCone::new(2).unwrap().into()],
        )
        .unwrap();
        let result = solve_conic_program(&model, &Default::default()).unwrap();
        assert!(!result.success);
        if off_diagonal == 0.0 {
            assert_eq!(result.status, OptimizationStatus::Unbounded);
            assert!(result.feasible && result.point[0] >= 0.0);
            assert!(
                result.unbounded_ray.unwrap()[0] > 0.0 && result.dual_infeasibility_ray.is_none()
            );
        } else {
            assert_eq!(result.status, OptimizationStatus::DualInfeasible);
            assert!(!result.feasible && result.unbounded_ray.is_none());
            assert!(result.dual_infeasibility_ray.unwrap()[0] > 0.0);
        }
    }
}

#[test]
fn zero_cost_cannot_certify_a_weakly_infeasible_matrix() {
    let model = ConicProgram::new(
        array![0.],
        Array2::zeros((0, 1)),
        Array1::zeros(0),
        array![[-1.], [0.], [0.]],
        array![0., 1e-8, 0.],
        vec![PositiveSemidefiniteCone::new(2).unwrap().into()],
    )
    .unwrap();
    let options = ConicInteriorPointOptions {
        max_iterations: 20,
        ..Default::default()
    };
    let result = solve_conic_program(&model, &options).unwrap();
    assert!(matches!(
        result.status,
        OptimizationStatus::MaxIterations | OptimizationStatus::NumericalError
    ));
    assert!(!result.success && !result.feasible && result.unbounded_ray.is_none());
    assert!(result.infeasibility_certificate.is_none() && result.duality_gap.is_none());
}

#[test]
fn cancelling_equalities_cannot_open_an_infeasible_matrix_face() {
    let model = ConicProgram::new(
        Array1::zeros(4),
        array![[1., 0., 0., 1.], [0., 0., 0., 1.], [0., 1., 0., 0.]],
        array![1., 1., 1e-8],
        array![[-1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., -1., 0.]],
        Array1::zeros(3),
        vec![PositiveSemidefiniteCone::new(2).unwrap().into()],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert!(matches!(
        result.status,
        OptimizationStatus::MaxIterations | OptimizationStatus::NumericalError
    ));
    assert!(!result.success && !result.feasible);
    assert!(result.duality_gap.is_none() && result.dual_lower_bound.is_none());
}

#[test]
fn nearly_parallel_row_cannot_bound_the_objective() {
    let model = ConicProgram::new(
        array![-1., -1.],
        Array2::zeros((0, 2)),
        Array1::zeros(0),
        array![[1., 1. + 1e-10]],
        array![0.],
        vec![NonnegativeCone::new(1).unwrap().into()],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert!(matches!(
        result.status,
        OptimizationStatus::Unbounded
            | OptimizationStatus::MaxIterations
            | OptimizationStatus::NumericalError
    ));
    assert!(!result.success && result.duality_gap.is_none() && result.dual_lower_bound.is_none());
}

#[test]
fn tiny_blocking_slope_prevents_an_unbounded_claim() {
    let model = ConicProgram::new(
        array![-1.],
        Array2::zeros((0, 1)),
        Array1::zeros(0),
        array![[1e-14]],
        array![1.],
        vec![NonnegativeCone::new(1).unwrap().into()],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::Optimal,
        "{}",
        result.message
    );
    assert!((result.point[0] / 1e14 - 1.0).abs() <= 1e-6);
    assert!(result.dual_infeasibility_ray.is_none() && result.unbounded_ray.is_none());
}

#[test]
fn tiny_uncancelled_dual_term_prevents_optimality() {
    let model = ConicProgram::new(
        array![-1., 0.],
        Array2::zeros((0, 2)),
        Array1::zeros(0),
        array![[1., 1e-14]],
        array![0.],
        vec![NonnegativeCone::new(1).unwrap().into()],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::Unbounded,
        "{}",
        result.message
    );
    let ray = result.unbounded_ray.unwrap();
    assert!(model.c().dot(&ray) < 0.);
    assert!(model.g().dot(&ray)[0] <= 0.);
}

#[test]
fn one_third_rounds_the_two_bounds_outward() {
    let model = ConicProgram::new(
        array![1.],
        array![[3.]],
        array![1.],
        Array2::zeros((0, 1)),
        Array1::zeros(0),
        vec![],
    )
    .unwrap();
    let result = solve_conic_program(&model, &Default::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal);
    let lower = result.dual_lower_bound.unwrap();
    assert_eq!(lower, 1.0 / 3.0);
    assert_eq!(result.objective_value, lower.next_up());
    assert_eq!(result.duality_gap, Some(result.objective_value - lower));
}

#[test]
fn progress_precedes_termination_without_history() {
    let options = ConicInteriorPointOptions {
        retain_history: false,
        ..Default::default()
    };
    let mut calls = Vec::new();
    let result = solve_conic_program_with_progress(&ball(), &options, &mut |record| {
        calls.push(record.iteration);
        assert!(record.tau > 0.0 && record.kappa > 0.0 && record.complementarity > 0.0);
        record.iteration == 2
    })
    .unwrap();
    assert_eq!(calls, vec![1, 2]);
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 2);
    assert!(result.history.is_empty() && result.duality_gap.is_none() && !result.success);
}

#[test]
fn invalid_options_and_iteration_limit() {
    let invalid = ConicInteriorPointOptions {
        step_fraction: 1.0,
        ..Default::default()
    };
    assert!(
        solve_conic_program(&ball(), &invalid)
            .unwrap_err()
            .to_string()
            .contains("step_fraction")
    );
    let options = ConicInteriorPointOptions {
        max_iterations: 4,
        history_stride: 2,
        history_limit: Some(2),
        ..Default::default()
    };
    let result = solve_conic_program(&ball(), &options).unwrap();
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert_eq!(
        result
            .history
            .iter()
            .map(|record| record.iteration)
            .collect::<Vec<_>>(),
        vec![2, 4]
    );
    assert!(!result.success && result.duality_gap.is_none());
}
