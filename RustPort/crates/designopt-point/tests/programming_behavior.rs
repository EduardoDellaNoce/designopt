//! Qualify native linear and convex quadratic results against analytic coefficient models.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, PivotRule, ProgramBounds, QuadraticProgram,
    SimplexOptions, solve_linear_program, solve_quadratic_program,
};
use ndarray::{Array1, array};

/// Freeze the regularized affine displacement model from the unmanned aerial vehicle (UAV) seed repair failure.
/// The objective is 0.4 + ds + 0.5e-8 * (dx0^2 + dx1^2 + ds^2).
/// Physical design coordinates stay in [0,1]^2. The slack displacement ds is unbounded.
fn affine_epigraph_displacement_program() -> QuadraticProgram {
    let mut program = QuadraticProgram::new(
        array![[5e-9, 0.0, 0.0], [0.0, 5e-9, 0.0], [0.0, 0.0, 5e-9]],
        array![0.0, 0.0, 1.0],
        ProgramBounds::new(
            array![-0.8, -0.9, f64::NEG_INFINITY],
            array![0.19999999999999996, 0.09999999999999998, f64::INFINITY],
        )
        .unwrap(),
    )
    .unwrap();
    program.constant = 0.4;
    program.constraints = LinearConstraints::new(
        array![
            [1.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, -1.0],
            [0.0, 0.0, -1.0]
        ],
        array![0.09999999999999998, 1.4, 0.0, 1.4],
        ndarray::Array2::zeros((0, 3)),
        Array1::zeros(0),
    )
    .unwrap();
    program
}

/// A represented vertex with a zero tangent must still receive the complete original-model KKT qualification.
#[test]
fn affine_epigraph_vertex_keeps_its_original_model_optimality_evidence() {
    let program = affine_epigraph_displacement_program();
    let options = ActiveSetOptions::default();
    let result = solve_quadratic_program(&program, array![0.0, 0.0, 0.0].view(), &options).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:#?}");
    assert!(result.success, "{result:#?}");
    assert_eq!(result.feasible, Some(true));
    assert!(
        result
            .point
            .iter()
            .zip([-0.8, -0.9, -0.9])
            .all(|(actual, expected)| (*actual - expected).abs() <= 8.0 * f64::EPSILON)
    );
    assert!((result.objective_value.unwrap() - (-0.4999999887)).abs() <= 8.0 * f64::EPSILON);
    assert!(result.evidence.primal_residual <= options.feasibility_tolerance);
    assert!(result.evidence.stationarity_residual.unwrap() <= options.optimality_tolerance);
    assert!(result.evidence.dual_residual.unwrap() <= options.optimality_tolerance);
    assert!(result.evidence.complementarity_residual.unwrap() <= options.optimality_tolerance);
    assert!(result.unbounded_ray.is_none());
}

/// A material negative working-set multiplier must prevent an optimality claim at the old epigraph vertex.
/// The shifted first-coordinate minimum is below its new lower bound, so the analytic optimum uses dx0=-0.85.
#[test]
fn stalled_epigraph_vertex_cannot_hide_a_material_multiplier_release() {
    let mut program = affine_epigraph_displacement_program();
    program.linear[0] = 8.7e-9;
    program.bounds = ProgramBounds::new(
        array![-0.85, -0.9, f64::NEG_INFINITY],
        array![0.19999999999999996, 0.09999999999999998, f64::INFINITY],
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    let at_analytic_minimum = result
        .point
        .iter()
        .zip([-0.85, -0.9, -0.9])
        .all(|(actual, expected)| (*actual - expected).abs() <= 8.0 * f64::EPSILON);
    assert!(
        (!result.success && result.status != OptimizationStatus::Optimal) || at_analytic_minimum,
        "a material coordinate-scale release cannot be hidden by a small absolute dual residual: {result:#?}"
    );
}

/// Stalled-point qualification must reject the same rounded vertex when its complete KKT residual exceeds a stricter tolerance.
#[test]
fn affine_epigraph_vertex_cannot_bypass_a_failed_original_model_certificate() {
    let program = affine_epigraph_displacement_program();
    let options = ActiveSetOptions {
        optimality_tolerance: 1e-18,
        ..Default::default()
    };
    let result = solve_quadratic_program(&program, array![0.0, 0.0, 0.0].view(), &options).unwrap();
    assert!(!result.success, "{result:#?}");
    assert_ne!(result.status, OptimizationStatus::Optimal, "{result:#?}");
    assert!(result.evidence.stationarity_residual.unwrap() > options.optimality_tolerance);
    assert!(result.unbounded_ray.is_none());
}

/// Verify a bounded linear vertex, its original inequality multipliers, and its independent gap.
#[test]
fn linear_vertex_has_original_model_optimality_evidence() {
    let bounds =
        ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY]).unwrap();
    let mut program = LinearProgram::new(array![-3.0, -2.0], bounds).unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0, 1.0], [1.0, 0.0]],
        array![4.0, 2.0],
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert_eq!(result.status, OptimizationStatus::Optimal);
    assert!(
        (&result.point - array![2.0, 2.0])
            .iter()
            .all(|v| v.abs() < 1e-9)
    );
    assert!((result.objective_value.unwrap() + 10.0).abs() < 1e-9);
    assert!(
        (&result.inequality_multipliers - array![2.0, 1.0])
            .iter()
            .all(|v| v.abs() < 1e-9)
    );
    assert!(result.evidence.duality_gap.unwrap().abs() < 1e-9);
    assert!(!result.history.is_empty());
}

/// Verify Phase-I cleanup with dependent equalities and an optimum requiring a finite upper bound.
#[test]
fn dependent_equalities_do_not_prevent_linear_feasibility() {
    let mut program = LinearProgram::new(
        array![-1.0, 0.0],
        ProgramBounds::new(array![0.0, 0.0], array![2.0, 2.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
        array![[1.0, 1.0], [2.0, 2.0]],
        array![3.0, 6.0],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert!(
        (&result.point - array![2.0, 1.0])
            .iter()
            .all(|v| v.abs() < 1e-9)
    );
    assert!(result.phase_one_iterations > 0);
}

/// Reject a tiny-box candidate that violates an original row by a material fraction of the coordinate width.
/// Inputs are equality and inequality versions of an impossible one-variable model on [0, 1e-12].
/// Return no value. Assertions require failed final feasibility after bound restoration.
#[test]
fn simplex_final_feasibility_rejects_violations_relative_to_a_narrow_coordinate() {
    let width = 1e-12;
    for equality in [false, true] {
        let mut program = LinearProgram::new(
            array![0.0],
            ProgramBounds::new(array![0.0], array![width]).unwrap(),
        )
        .unwrap();
        program.constraints = if equality {
            LinearConstraints::new(
                ndarray::Array2::zeros((0, 1)),
                array![],
                array![[1.0]],
                array![2.0 * width],
            )
        } else {
            LinearConstraints::new(
                array![[-1.0]],
                array![-2.0 * width],
                ndarray::Array2::zeros((0, 1)),
                array![],
            )
        }
        .unwrap();
        let options = SimplexOptions::default();
        let result = solve_linear_program(&program, &options).unwrap();
        assert!(!result.success, "equality={equality}: {result:?}");
        assert_eq!(
            result.feasible,
            Some(false),
            "equality={equality}: {result:?}"
        );
        assert!(result.evidence.primal_residual > options.feasibility_tolerance);
    }
}

/// Accept equation rounding that lies within the coordinate-width allowance.
/// Input is the zero-objective equation 49*x=1 on [0,100], with a 1e-18 feasibility tolerance.
/// Return no value. Assertions require the rounded equation to pass final numerical feasibility.
#[test]
fn simplex_final_feasibility_accepts_row_roundoff_within_the_coordinate_scale() {
    let mut program = LinearProgram::new(
        array![0.0],
        ProgramBounds::new(array![0.0], array![100.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 1)),
        array![],
        array![[49.0]],
        array![1.0],
    )
    .unwrap();
    let options = SimplexOptions {
        feasibility_tolerance: 1e-18,
        ..SimplexOptions::default()
    };
    let result = solve_linear_program(&program, &options).unwrap();
    let residual = (49.0 * result.point[0] - 1.0).abs();
    assert!(residual > options.feasibility_tolerance);
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert_eq!(result.feasible, Some(true));
    assert!(result.evidence.primal_residual <= options.feasibility_tolerance);
}

/// Keep a finite feasible origin qualified when coordinate-scale sums exceed the floating-point range.
/// Input is the zero objective with x1+x2<=1 on [-1e308,1e308]^2.
/// Return no value. Assertions require finite primal evidence and an optimal feasible result.
#[test]
fn simplex_final_feasibility_normalizes_huge_finite_coordinate_allowances() {
    let mut program = LinearProgram::new(
        array![0.0, 0.0],
        ProgramBounds::new(array![-1e308, -1e308], array![1e308, 1e308]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0, 1.0]],
        array![1.0],
        ndarray::Array2::zeros((0, 2)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert_eq!(result.status, OptimizationStatus::Optimal);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.point, array![0.0, 0.0]);
    assert!(result.evidence.primal_residual.is_finite());
}

/// Require a separating certificate for inconsistent affine rows and an improving ray for unbounded rows.
#[test]
fn linear_infeasible_and_unbounded_outcomes_are_distinct() {
    let mut program =
        LinearProgram::new(array![-1.0], ProgramBounds::unbounded(1).unwrap()).unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0], [-1.0]],
        array![1.0, -2.0],
        ndarray::Array2::zeros((0, 1)),
        Array1::zeros(0),
    )
    .unwrap();
    let impossible = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(
        impossible.status,
        OptimizationStatus::Infeasible,
        "{}",
        impossible.message
    );
    assert!(!impossible.success);
    assert_eq!(impossible.feasible, None);
    assert!(impossible.infeasibility_certificate.unwrap().contradiction > 0.0);
    program.constraints = LinearConstraints::empty(1);
    let unbounded = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(
        unbounded.status,
        OptimizationStatus::Unbounded,
        "{}",
        unbounded.message
    );
    assert!(!unbounded.success);
    assert_eq!(unbounded.feasible, Some(true));
    assert!(unbounded.unbounded_ray.unwrap()[0] > 0.0);
}

/// Keep small resolved objective coefficients active and preserve truthful zero-budget termination.
#[test]
fn small_linear_costs_and_zero_pivot_budgets_keep_their_meaning() {
    let program = LinearProgram::new(
        array![-1e-12, -1.0],
        ProgramBounds::new(array![0.0, 0.0], array![1e15, 1.0]).unwrap(),
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert!((result.objective_value.unwrap() + 1001.0).abs() < 1e-8);
    let limited = solve_linear_program(
        &program,
        &SimplexOptions {
            max_iterations: 0,
            ..SimplexOptions::default()
        },
    )
    .unwrap();
    assert_eq!(limited.status, OptimizationStatus::MaxIterations);
    assert!(!limited.success);
    assert_eq!(limited.n_iterations, 0);
}

/// Verify native feasibility repair and the multiplier of a binding quadratic inequality.
#[test]
fn quadratic_active_constraint_returns_lagrangian_multipliers() {
    let mut program = QuadraticProgram::new(
        array![[1.0, 0.0], [0.0, 1.0]],
        array![-4.0, -2.0],
        ProgramBounds::new(array![0.0, 0.0], array![4.0, 4.0]).unwrap(),
    )
    .unwrap();
    program.constant = 5.0;
    program.constraints = LinearConstraints::new(
        array![[1.0, 1.0]],
        array![2.0],
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![4.0, 4.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(
        result.success,
        "{}: {:?}, x={:?}",
        result.message, result.evidence, result.point
    );
    assert!(
        (&result.point - array![1.5, 0.5])
            .iter()
            .all(|v| v.abs() < 1e-8)
    );
    assert!((result.inequality_multipliers[0] - 1.0).abs() < 1e-8);
    assert!(result.evidence.stationarity_residual.unwrap() < 1e-9);
}

/// Accept rank-deficient curvature and dependent equalities without inventing uniqueness.
#[test]
fn quadratic_rank_cases_keep_feasibility_and_stationarity() {
    let mut program = QuadraticProgram::new(
        array![[1.0, 0.0], [0.0, 0.0]],
        array![-2.0, 0.0],
        ProgramBounds::unbounded(2).unwrap(),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 7.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert!((result.point[0] - 1.0).abs() < 1e-9);
    assert_eq!(result.point[1], 7.0);
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
        array![[1.0, 1.0], [2.0, 2.0]],
        array![2.0, 4.0],
    )
    .unwrap();
    let equality = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(
        equality.success,
        "{}: {:?}",
        equality.message, equality.evidence
    );
    assert!(
        (&equality.point - array![1.0, 1.0])
            .iter()
            .all(|v| v.abs() < 1e-8)
    );
}

/// Reject negative curvature and distinguish a flat descending ray from inconsistent constraints.
#[test]
fn quadratic_nonconvex_infeasible_and_unbounded_cases_do_not_report_success() {
    assert!(
        QuadraticProgram::new(
            array![[-1e-200]],
            array![0.0],
            ProgramBounds::unbounded(1).unwrap()
        )
        .is_err()
    );
    assert!(
        QuadraticProgram::new(
            array![[1.0, 2.0], [2.0, 1.0]],
            array![0.0, 0.0],
            ProgramBounds::unbounded(2).unwrap()
        )
        .is_err()
    );
    let mut program = QuadraticProgram::new(
        array![[1.0, 0.0], [0.0, 0.0]],
        array![0.0, -1.0],
        ProgramBounds::unbounded(2).unwrap(),
    )
    .unwrap();
    let unbounded = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(
        unbounded.status,
        OptimizationStatus::Unbounded,
        "{}",
        unbounded.message
    );
    assert!(!unbounded.success);
    program.constraints = LinearConstraints::new(
        array![[0.0, 1.0], [0.0, -1.0]],
        array![0.0, -1.0],
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
    )
    .unwrap();
    let infeasible = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(
        infeasible.status,
        OptimizationStatus::Infeasible,
        "{}",
        infeasible.message
    );
    assert!(!infeasible.success);
}

/// Resolve a classical degenerate simplex model without cycling or false unboundedness.
#[test]
fn degenerate_linear_vertices_keep_bland_pivots_bounded() {
    let mut program = LinearProgram::new(
        array![-10.0, 57.0, 9.0, 24.0],
        ProgramBounds::new(Array1::zeros(4), Array1::from_elem(4, f64::INFINITY)).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![
            [0.5, -5.5, -2.5, 9.0],
            [0.5, -1.5, -0.5, 1.0],
            [1.0, 0.0, 0.0, 0.0]
        ],
        array![0.0, 0.0, 1.0],
        ndarray::Array2::zeros((0, 4)),
        Array1::zeros(0),
    )
    .unwrap();
    let result = solve_linear_program(
        &program,
        &SimplexOptions {
            pivot_rule: PivotRule::Bland,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        result.success,
        "{}: {:?}, x={:?}, history={:?}",
        result.message, result.evidence, result.point, result.history
    );
    assert!((result.objective_value.unwrap() + 1.0).abs() < 1e-9);
}

/// A one-pivot budget exposes the documented Dantzig or Bland entering-column decision.
#[test]
fn pivot_policy_controls_the_partial_linear_candidate() {
    let program = LinearProgram::new(
        array![-1.0, -2.0],
        ProgramBounds::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap(),
    )
    .unwrap();
    assert_eq!(SimplexOptions::default().pivot_rule, PivotRule::Dantzig);
    for (pivot_rule, expected, value) in [
        (PivotRule::Dantzig, array![0.0, 1.0], -2.0),
        (PivotRule::Bland, array![1.0, 0.0], -1.0),
    ] {
        let result = solve_linear_program(
            &program,
            &SimplexOptions {
                pivot_rule,
                max_iterations: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.status, OptimizationStatus::MaxIterations);
        assert_eq!(result.point, expected);
        assert_eq!(result.objective_value, Some(value));
    }
}

/// A displacement repair preserves an unconstrained start coordinate and retains its separate numerical evidence.
#[test]
fn quadratic_repair_preserves_the_supplied_free_coordinate() {
    let mut program = QuadraticProgram::new(
        array![[1.0, 0.0], [0.0, 1.0]],
        array![0.0, -10.0],
        ProgramBounds::unbounded(2).unwrap(),
    )
    .unwrap();
    program.constant = 25.0;
    program.constraints = LinearConstraints::new(
        array![[-1.0, 0.0]],
        array![-1.0],
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 5.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(result.success, "{result:?}");
    assert!((result.initial_point[0] - 1.0).abs() < 1e-10);
    assert_eq!(result.initial_point[1], 5.0);
    let preparation = result.preparation_result.as_ref().unwrap();
    assert!(result.preparation_program.is_some());
    assert!(preparation.success);
    assert_eq!(result.phase_one_iterations, preparation.n_iterations);
}

/// A denied repair keeps the supplied clipped start instead of replacing it by the simplex origin.
#[test]
fn exhausted_quadratic_preparation_keeps_the_supplied_start() {
    let mut program = QuadraticProgram::new(
        array![[1.0]],
        array![0.0],
        ProgramBounds::new(array![-3.0], array![3.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[-1.0]],
        array![-1.0],
        ndarray::Array2::zeros((0, 1)),
        Array1::zeros(0),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![-2.5].view(),
        &ActiveSetOptions {
            feasibility_max_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.point, array![-2.5]);
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert_eq!(result.feasible, Some(false));
    assert!(!result.success);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(
        result.preparation_result.unwrap().status,
        OptimizationStatus::MaxIterations
    );
}

/// A nonfinite tangent calculation returns the accepted finite start without counting a completed step.
#[test]
fn overflowing_quadratic_tangent_keeps_zero_completed_iterations() {
    let program = QuadraticProgram::new(
        array![[f64::MIN_POSITIVE]],
        array![-f64::MAX],
        ProgramBounds::unbounded(1).unwrap(),
    )
    .unwrap();
    let result =
        solve_quadratic_program(&program, array![0.0].view(), &ActiveSetOptions::default())
            .unwrap();
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.feasible, Some(true));
    assert!(!result.success);
}

/// An equality-normal large gradient must not hide a material lower-bound multiplier in another coordinate.
#[test]
fn quadratic_release_uses_coordinate_contributions() {
    let mut program = QuadraticProgram::new(
        ndarray::Array2::zeros((2, 2)),
        array![1e20, -1e-4],
        ProgramBounds::new(array![f64::NEG_INFINITY, 0.0], array![f64::INFINITY, 1.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        Array1::zeros(0),
        array![[1.0, 0.0]],
        array![0.0],
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(result.success, "{result:?}");
    assert_eq!(result.point, array![0.0, 1.0]);
}

/// Projection roundoff from an equality-normal gradient does not become a flat recession direction.
#[test]
fn rotated_equality_normal_gradient_has_a_stationary_quadratic_result() {
    let row = array![0.3, 0.7, 1.1];
    let mut program = QuadraticProgram::new(
        ndarray::Array2::zeros((3, 3)),
        &row * 1e6,
        ProgramBounds::unbounded(3).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 3)),
        Array1::zeros(0),
        row.insert_axis(ndarray::Axis(0)),
        array![0.0],
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        Array1::zeros(3).view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
    assert!(result.unbounded_ray.is_none());
}

/// Keep tiny positive curvature finite and identify tight zero-multiplier bounds correctly.
#[test]
fn small_positive_quadratic_curvature_is_not_an_unbounded_ray() {
    let program = QuadraticProgram::new(
        array![[1.0, 0.0], [0.0, 1e-20]],
        array![0.0, -1.0],
        ProgramBounds::unbounded(2).unwrap(),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert!((result.point[1] / 5e19 - 1.0).abs() < 1e-12);
    assert!(result.unbounded_ray.is_none());
    let fixed = QuadraticProgram::new(
        array![[0.0]],
        array![0.0],
        ProgramBounds::new(array![2.0], array![2.0]).unwrap(),
    )
    .unwrap();
    let result =
        solve_quadratic_program(&fixed, array![2.0].view(), &ActiveSetOptions::default()).unwrap();
    assert!(result.success, "{}", result.message);
    assert_eq!(result.active_inequalities.to_vec(), vec![true, true]);
    assert_eq!(result.lower_bound_multipliers[0], 0.0);
    assert_eq!(result.upper_bound_multipliers[0], 0.0);
}

/// Keep extreme finite bound violations visible instead of dividing them by an overflowed scale.
#[test]
fn large_fixed_bounds_never_certify_the_unrepaired_infeasible_start() {
    let fixed = 1e308;
    let program = QuadraticProgram::new(
        array![[0.0]],
        array![0.0],
        ProgramBounds::new(array![fixed], array![fixed]).unwrap(),
    )
    .unwrap();
    for start in [9e307, -1e308] {
        for repair_budget in [0, 1000] {
            let result = solve_quadratic_program(
                &program,
                array![start].view(),
                &ActiveSetOptions {
                    feasibility_max_iterations: repair_budget,
                    ..ActiveSetOptions::default()
                },
            )
            .unwrap();
            assert!(
                !(result.status == OptimizationStatus::Optimal && result.point[0] == start),
                "an unrepaired infeasible start was certified: {:?}",
                result
            );
            if result.success {
                assert_eq!(result.feasible, Some(true));
                assert_eq!(result.point[0], fixed);
            } else if repair_budget == 0 {
                assert_eq!(result.feasible, Some(false));
                assert!(result.evidence.primal_residual > 1e-9);
            }
        }
    }
}

/// Strictly positive diagonal perturbations have finite minima even when computed eigenvalue signs are uncertain.
#[test]
fn unresolved_small_positive_curvature_cannot_certify_unboundedness() {
    let explicit = array![
        [1.000000000000001, 2.0, 3.0],
        [2.0, 4.000000000000001, 6.0],
        [3.0, 6.0, 9.000000000000002]
    ];
    let program = QuadraticProgram::new(
        explicit,
        array![2.0, -1.0, 0.0],
        ProgramBounds::unbounded(3).unwrap(),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_ne!(result.status, OptimizationStatus::Unbounded, "{:?}", result);
    assert!(result.unbounded_ray.is_none());
    for u in [
        array![1.0, 2.0, 3.0],
        array![1.0, 3.0, 1.0],
        array![2.0, 1.0, 3.0],
    ] {
        for delta in [2e-14, 1e-14, 5e-15, 2e-15, 1e-15] {
            let q = ndarray::Array2::from_shape_fn((3, 3), |(i, j)| {
                u[i] * u[j] + if i == j { delta } else { 0.0 }
            });
            if (0..3).any(|j| q[(j, j)] <= u[j] * u[j]) {
                continue;
            }
            let program = QuadraticProgram::new(
                q,
                array![u[1], -u[0], 0.0],
                ProgramBounds::unbounded(3).unwrap(),
            )
            .unwrap();
            let result = solve_quadratic_program(
                &program,
                array![0.0, 0.0, 0.0].view(),
                &ActiveSetOptions::default(),
            )
            .unwrap();
            assert_ne!(
                result.status,
                OptimizationStatus::Unbounded,
                "u={u:?}, delta={delta}, result={result:?}"
            );
            assert!(result.unbounded_ray.is_none());
        }
    }
    let u = array![1.0, 3.0, 1.0];
    let q = ndarray::Array2::from_shape_fn((3, 3), |(i, j)| u[i] * u[j]);
    let program = QuadraticProgram::new(
        q,
        array![3.0, -1.0, 0.0],
        ProgramBounds::unbounded(3).unwrap(),
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Unbounded, "{:?}", result);
}

/// Attempt represented finite Newton displacements even when their magnitudes are below a unit-scaled threshold.
#[test]
fn small_representable_quadratic_steps_reach_the_stationary_minimum() {
    for (q, c, start) in [
        (1e16, -2.0, 0.0),
        (1e12, -2.0, 0.0),
        (1.0, -200000000.00000003, 1e8),
    ] {
        let expected = -c / (2.0 * q);
        let program =
            QuadraticProgram::new(array![[q]], array![c], ProgramBounds::unbounded(1).unwrap())
                .unwrap();
        let result =
            solve_quadratic_program(&program, array![start].view(), &ActiveSetOptions::default())
                .unwrap();
        assert!(result.success, "q={q}, c={c}, start={start}: {result:?}");
        assert_ne!(result.point[0], start);
        assert!((result.point[0] - expected).abs() <= 8.0 * f64::EPSILON * expected.abs());
        assert!(result.evidence.stationarity_residual.unwrap() <= 1e-9);
    }
}

/// Rounded flat tangent components must not invalidate an independently certified bounded optimum.
#[test]
fn redundant_bounded_constraints_keep_their_zero_curvature_optimum() {
    let mut program = QuadraticProgram::new(
        ndarray::Array2::zeros((2, 2)),
        array![-3.0, -3.0],
        ProgramBounds::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[2.0, 4.0], [1.0, 0.0], [4.0, 4.0], [2.0, 2.0]],
        array![2.0, 4.0, 0.0, 0.0],
        ndarray::Array2::zeros((0, 2)),
        array![],
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert!(result.success, "{:?}", result);
    assert!(result.objective_value.unwrap().abs() <= 1e-9);
    assert!(result.evidence.duality_gap.unwrap().abs() <= 1e-9);
}

/// Near-dependent affine rows can leave only the origin; their small directional slopes cannot prove unboundedness.
#[test]
fn near_dependent_affine_rows_never_certify_a_false_recession_ray() {
    for delta in [1e-6, 1e-10, 1e-12, 1e-14] {
        for inequalities in [false, true] {
            let constraints = if inequalities {
                LinearConstraints::new(
                    array![[1.0, 0.0], [1.0, delta], [-1.0, 0.0], [-1.0, -delta]],
                    array![0.0, 0.0, 0.0, 0.0],
                    ndarray::Array2::zeros((0, 2)),
                    array![],
                )
                .unwrap()
            } else {
                LinearConstraints::new(
                    ndarray::Array2::zeros((0, 2)),
                    array![],
                    array![[1.0, 0.0], [1.0, delta]],
                    array![0.0, 0.0],
                )
                .unwrap()
            };
            let bounds = ProgramBounds::unbounded(2).unwrap();
            let mut linear = LinearProgram::new(array![0.0, -1.0], bounds.clone()).unwrap();
            linear.constraints = constraints.clone();
            let mut quadratic =
                QuadraticProgram::new(ndarray::Array2::zeros((2, 2)), array![0.0, -1.0], bounds)
                    .unwrap();
            quadratic.constraints = constraints;
            let results = [
                solve_linear_program(&linear, &SimplexOptions::default()).unwrap(),
                solve_quadratic_program(
                    &quadratic,
                    array![0.0, 0.0].view(),
                    &ActiveSetOptions::default(),
                )
                .unwrap(),
            ];
            for result in results {
                assert!(
                    matches!(
                        result.status,
                        OptimizationStatus::Optimal | OptimizationStatus::NumericalError
                    ),
                    "delta={delta}, inequalities={inequalities}: {result:?}"
                );
                assert!(result.unbounded_ray.is_none());
                if result.success {
                    assert!(result.point.iter().all(|&coordinate| coordinate == 0.0));
                    assert_eq!(result.objective_value, Some(0.0));
                }
            }
        }
    }
}

/// Reliable affine origin and direction signs retain valid unbounded certificates in both native solvers.
#[test]
fn exact_affine_recession_rows_keep_valid_unbounded_results() {
    for fixed in [0.0, 2.0] {
        let constraints = LinearConstraints::new(
            array![[0.0, -1.0]],
            array![0.0],
            array![[1.0, 0.0]],
            array![fixed],
        )
        .unwrap();
        let bounds = ProgramBounds::unbounded(2).unwrap();
        let mut linear = LinearProgram::new(array![0.0, -1.0], bounds.clone()).unwrap();
        linear.constraints = constraints.clone();
        let mut quadratic =
            QuadraticProgram::new(ndarray::Array2::zeros((2, 2)), array![0.0, -1.0], bounds)
                .unwrap();
        quadratic.constraints = constraints;
        for result in [
            solve_linear_program(&linear, &SimplexOptions::default()).unwrap(),
            solve_quadratic_program(
                &quadratic,
                array![fixed, 0.0].view(),
                &ActiveSetOptions::default(),
            )
            .unwrap(),
        ] {
            assert_eq!(result.status, OptimizationStatus::Unbounded, "{result:?}");
            assert!(!result.success);
            assert_eq!(result.point[0], fixed);
            let ray = result.unbounded_ray.unwrap();
            assert_eq!(ray[0], 0.0);
            assert!(ray[1] > 0.0);
        }
    }
}

/// A recession direction cannot establish unboundedness when a tolerant origin hides contradictory affine rows.
#[test]
fn approximately_feasible_origins_cannot_certify_infeasible_models_unbounded() {
    for epsilon in [1e-6, 1e-9, 1e-12, 1e-14] {
        for inequalities in [false, true] {
            let constraints = if inequalities {
                LinearConstraints::new(
                    array![[1.0, 0.0], [-1.0, 0.0]],
                    array![0.0, -epsilon],
                    ndarray::Array2::zeros((0, 2)),
                    array![],
                )
                .unwrap()
            } else {
                LinearConstraints::new(
                    ndarray::Array2::zeros((0, 2)),
                    array![],
                    array![[1.0, 0.0], [1.0, 0.0]],
                    array![0.0, epsilon],
                )
                .unwrap()
            };
            let bounds = ProgramBounds::unbounded(2).unwrap();
            let mut linear = LinearProgram::new(array![0.0, -1.0], bounds.clone()).unwrap();
            linear.constraints = constraints.clone();
            let mut quadratic =
                QuadraticProgram::new(ndarray::Array2::zeros((2, 2)), array![0.0, -1.0], bounds)
                    .unwrap();
            quadratic.constraints = constraints;
            for result in [
                solve_linear_program(&linear, &SimplexOptions::default()).unwrap(),
                solve_quadratic_program(
                    &quadratic,
                    array![0.0, 0.0].view(),
                    &ActiveSetOptions::default(),
                )
                .unwrap(),
            ] {
                assert!(
                    matches!(
                        result.status,
                        OptimizationStatus::Infeasible | OptimizationStatus::NumericalError
                    ),
                    "epsilon={epsilon}, inequalities={inequalities}: {result:?}"
                );
                assert!(!result.success);
                assert!(result.unbounded_ray.is_none());
                if epsilon <= 1e-10 {
                    assert_eq!(
                        result.feasible,
                        Some(true),
                        "Finite-point tolerance remains separate."
                    );
                }
            }
        }
    }
}

/// A rounded zero affine residual cannot substitute for an exactly feasible floating-point origin.
#[test]
fn rounded_affine_origins_leave_real_unboundedness_unclassified() {
    let constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        array![],
        array![[3.0, 0.0]],
        array![1.0],
    )
    .unwrap();
    let bounds = ProgramBounds::unbounded(2).unwrap();
    let mut linear = LinearProgram::new(array![0.0, -1.0], bounds.clone()).unwrap();
    linear.constraints = constraints.clone();
    let mut quadratic =
        QuadraticProgram::new(ndarray::Array2::zeros((2, 2)), array![0.0, -1.0], bounds).unwrap();
    quadratic.constraints = constraints;
    for result in [
        solve_linear_program(&linear, &SimplexOptions::default()).unwrap(),
        solve_quadratic_program(
            &quadratic,
            array![1.0 / 3.0, 0.0].view(),
            &ActiveSetOptions::default(),
        )
        .unwrap(),
    ] {
        assert_eq!(
            result.status,
            OptimizationStatus::NumericalError,
            "{result:?}"
        );
        assert_eq!(result.feasible, Some(true));
        assert!(!result.success);
        assert!(result.unbounded_ray.is_none());
    }
}

/// Solve epigraph models whose second-to-last coordinate has a column near 1e-10.
///
/// Regression: the working-set test compared whole-vector rounding with that tiny coordinate scale, so
/// it never reached the multiplier signs. The singular-value multiplier solve also lost the small
/// singular direction of nearly dependent rows and returned a wrong sign.
/// Both stopped the solve with `no_representable_progress` instead of the optimum.
/// Domain: positive curvature, finite box on the design coordinates, free epigraph slack.
#[test]
fn quadratic_program_certifies_vertex_with_tiny_coordinate_column() {
    let nearly_dependent = array![
        [0.04, 6.6e-10, -1.0],
        [-0.68, -3e-11, -1.0],
        [0.97, -2.8e-10, -1.0]
    ];
    let tiny_scale = array![[3e-10, -1.0], [-6.6e-10, -1.0], [2.1e-10, -1.0]];
    let cases = [
        (nearly_dependent, array![0.06, 0.06, 0.06], 5e-9, -0.06),
        (tiny_scale, array![0.03, 0.05, 0.03], 0.5, -0.03),
    ];
    for (matrix, rhs, quadratic, slack) in cases {
        let n = matrix.ncols();
        let mut lower = Array1::from_elem(n, -0.5);
        let mut upper = Array1::from_elem(n, 0.5);
        lower[n - 1] = f64::NEG_INFINITY;
        upper[n - 1] = f64::INFINITY;
        let mut linear = Array1::zeros(n);
        linear[n - 1] = 1.0;
        let mut program = QuadraticProgram::new(
            ndarray::Array2::from_diag_elem(n, quadratic),
            linear,
            ProgramBounds::new(lower, upper).unwrap(),
        )
        .unwrap();
        program.constraints = LinearConstraints::new(
            matrix,
            rhs,
            ndarray::Array2::zeros((0, n)),
            Array1::zeros(0),
        )
        .unwrap();
        let result = solve_quadratic_program(
            &program,
            Array1::zeros(n).view(),
            &ActiveSetOptions::default(),
        )
        .unwrap();
        assert_eq!(
            result.status,
            OptimizationStatus::Optimal,
            "{}",
            result.message
        );
        assert!(result.success);
        assert!((result.point[n - 1] - slack).abs() < 1e-8);
        assert!(
            result
                .inequality_multipliers
                .iter()
                .all(|value| *value >= 0.0)
        );
        // Slack stationarity: 1 + 2*q*s equals the sum of the multipliers.
        let multiplier_sum: f64 = result.inequality_multipliers.iter().sum();
        assert!((multiplier_sum - (1.0 + 2.0 * quadratic * slack)).abs() < 1e-6);
    }
}

/// Protects against a regression where acceptance discards the final small correction.
/// A start inside the stationarity tolerance still reaches the corrected point.
#[test]
fn active_set_acceptance_applies_the_final_small_correction() {
    let bounds = ProgramBounds::unbounded(1).unwrap();
    let program = QuadraticProgram::new(array![[1.0]], array![-2.0], bounds).unwrap();
    let result = solve_quadratic_program(
        &program,
        array![1.0 + 1e-9].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal);
    assert!((result.point[0] - 1.0).abs() < 1e-14);
}
