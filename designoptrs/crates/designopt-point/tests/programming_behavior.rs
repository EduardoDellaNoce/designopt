//! Qualify native linear and convex quadratic results against analytic coefficient models.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, PivotRule, ProgramBounds, QuadraticProgram,
    SimplexOptions, TangentBasis, solve_linear_program, solve_quadratic_program,
};
use ndarray::{Array1, array};

/// Return the regularized affine epigraph displacement model of the unmanned aerial vehicle (UAV) seed repair failure.
fn affine_epigraph_displacement_program() -> QuadraticProgram {
    // The objective is `0.4 + ds + 0.5e-8 (dx0^2 + dx1^2 + ds^2)`, with `dx` in `[0, 1]^2` and a free slack `ds`.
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

/// A material negative working-set multiplier prevents an optimality claim at the old epigraph vertex.
#[test]
fn stalled_epigraph_vertex_cannot_hide_a_material_multiplier_release() {
    // The shifted first-coordinate minimum is below its new lower bound, so the analytic optimum uses `dx0 = -0.85`.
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

/// Simplex final feasibility rejects a tiny-box model that violates a row by a material fraction of the coordinate width.
#[test]
fn simplex_final_feasibility_rejects_violations_relative_to_a_narrow_coordinate() {
    // The bound width scales the row, so Phase I keeps a unit-sized artificial sum.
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
            result.status,
            OptimizationStatus::Infeasible,
            "equality={equality}: {result:?}"
        );
        assert!(result.infeasibility_certificate.is_some());
        assert!(result.evidence.primal_residual > options.feasibility_tolerance);
    }
}

/// Simplex final feasibility accepts equation rounding within the coordinate-width allowance.
#[test]
fn simplex_final_feasibility_accepts_row_roundoff_within_the_coordinate_scale() {
    let mut program = LinearProgram::new(
        array![0.0],
        ProgramBounds::new(array![0.0], array![1000.0]).unwrap(),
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

/// Simplex final feasibility keeps a finite feasible origin qualified when scaled sums exceed the floating-point range.
#[test]
fn simplex_final_feasibility_normalizes_huge_finite_coordinate_allowances() {
    // The tableau origin of `x1 + x2 <= 1` on `[-1e308, 1e308]^2` is the lower corner.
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
    assert_eq!(result.point, array![-1e308, -1e308]);
    assert!(result.evidence.primal_residual.is_finite());
}

/// The simplex pivots in scaled, shifted coordinates and reports its multipliers in caller units.
#[test]
fn simplex_pivots_in_scaled_shifted_coordinates_and_reports_caller_units() {
    // The tableau works per full bound width, so Dantzig enters the wide coordinate first.
    // The nonzero lower bound is the tableau origin, so it needs no Phase I.
    let bounds =
        ProgramBounds::new(array![2.0, 0.0, f64::NEG_INFINITY], array![3.0, 10.0, 4.0]).unwrap();
    let mut program = LinearProgram::new(array![-1.0, -0.5, -1.0], bounds).unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0, 1.0, 0.0]],
        array![8.0],
        ndarray::Array2::zeros((0, 3)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(result.success, "{}: {:?}", result.message, result.evidence);
    assert_eq!(result.n_iterations, 3);
    assert_eq!(result.phase_one_iterations, 0);
    assert_eq!(result.phase_one_objective, None);
    assert_eq!(result.initial_point, array![2.0, 0.0, 0.0]);
    let close = |actual: &Array1<f64>, expected: Array1<f64>| {
        (actual - &expected).iter().all(|v| v.abs() < 1e-12)
    };
    assert!(close(&result.history[0].point, array![2.0, 6.0, 0.0]));
    assert!(close(&result.point, array![3.0, 5.0, 4.0]));
    assert!(close(&result.inequality_multipliers, array![0.5]));
    assert!(close(
        &result.upper_bound_multipliers,
        array![0.5, 0.0, 1.0]
    ));
    assert!(close(
        &result.lower_bound_multipliers,
        array![0.0, 0.0, 0.0]
    ));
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

/// Build a zero-objective model with only equality rows, for the certificate and shift tests.
fn equality_feasibility_program(
    rows: ndarray::Array2<f64>,
    rhs: Array1<f64>,
    bounds: ProgramBounds,
) -> LinearProgram {
    let n = rows.ncols();
    let mut program = LinearProgram::new(Array1::zeros(n), bounds).unwrap();
    program.constraints =
        LinearConstraints::new(ndarray::Array2::zeros((0, n)), array![], rows, rhs).unwrap();
    program
}

/// The simplex claims an optimum only with a verified dual bound.
#[test]
fn simplex_requires_a_verified_dual_bound_to_claim_an_optimum() {
    // `x = t * [1, 0, 1]` is unbounded with slope `-1e-11`, below the relative cost threshold, and the degenerate
    // row `x1 - x3 <= 0` gives a zero step, so the basis stops at the origin without a finite dual bound.
    let bounds = ProgramBounds::new(Array1::zeros(3), Array1::from_elem(3, f64::INFINITY)).unwrap();
    let mut program = LinearProgram::new(array![-1e-11, 1.0, 0.0], bounds).unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0, 0.0, -1.0]],
        Array1::zeros(1),
        ndarray::Array2::zeros((0, 3)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success);
    assert_eq!(result.evidence.dual_lower_bound, None);
}

/// The simplex pivot tolerance solves a degenerate barycentric distance program without a `NumericalError`.
#[test]
fn simplex_pivot_tolerance_solves_a_degenerate_distance_program() {
    // The source lies about `1e-6` from a target vertex; rational arithmetic gives the distance `7.4202298256e-7`.
    // Without the pivot tolerance, rounding-level pivots damage the tableau, and the endpoint checks refuse the point.
    let targets = [
        [0.949999340241, 0.49922942707],
        [0.807928952294, 0.828145943658],
        [0.27125274254, 0.112476204338],
        [0.238798315376, 0.133566267997],
    ];
    let source = [0.807927970867, 0.828146393507];
    let mut matrix = ndarray::Array2::zeros((4, 5));
    let mut rhs = Array1::zeros(4);
    for j in 0..2 {
        for (vertex, target) in targets.iter().enumerate() {
            matrix[[2 * j, vertex]] = target[j];
            matrix[[2 * j + 1, vertex]] = -target[j];
        }
        matrix[[2 * j, 4]] = -1.0;
        matrix[[2 * j + 1, 4]] = -1.0;
        rhs[2 * j] = source[j];
        rhs[2 * j + 1] = -source[j];
    }
    let mut program = LinearProgram::new(
        array![0.0, 0.0, 0.0, 0.0, 1.0],
        ProgramBounds::new(Array1::zeros(5), Array1::ones(5)).unwrap(),
    )
    .unwrap();
    program.constraints =
        LinearConstraints::new(matrix, rhs, array![[1.0, 1.0, 1.0, 1.0, 0.0]], array![1.0])
            .unwrap();
    let options = SimplexOptions {
        max_iterations: 1000,
        pivot_rule: PivotRule::Bland,
        feasibility_tolerance: 1e-9,
        optimality_tolerance: 1e-9,
        retain_history: false,
        ..SimplexOptions::default()
    };
    let result = solve_linear_program(&program, &options).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
    assert!((result.objective_value.unwrap() - 7.4202298256e-7).abs() < 1e-15);
}

/// The simplex pivot tolerance keeps the unbounded ray of a model with a rounding-level tableau entry.
#[test]
fn simplex_pivot_tolerance_keeps_the_unbounded_ray() {
    // `x = t * [1, 2, 9]` is feasible with objective `-51 t`. Without the pivot tolerance,
    // the third pivot divides by rounding and stops at the origin without dual evidence.
    let bounds = ProgramBounds::new(Array1::zeros(3), Array1::from_elem(3, f64::INFINITY)).unwrap();
    let mut program = LinearProgram::new(array![2.0, -4.0, -5.0], bounds).unwrap();
    program.constraints = LinearConstraints::new(
        array![[2.0, -1.0, 0.0], [3.0, 3.0, -1.0], [-5.0, -2.0, 1.0]],
        Array1::zeros(3),
        ndarray::Array2::zeros((0, 3)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Unbounded, "{result:?}");
    assert!(!result.success);
    let ray = result.unbounded_ray.unwrap();
    assert!(
        (&ray / ray[0] - array![1.0, 2.0, 9.0])
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
}

/// The plain fallback tableau reaches the optimum when the pivot tolerance hides a true small blocking entry.
#[test]
fn simplex_pivot_tolerance_keeps_a_true_small_blocking_entry() {
    // The column of `x` is `[2^-40, -1]`, so the pivot floor `1e-11` hides its only blocking row,
    // and the guarded tableau proposes a ray that the first row refuses. The optimum is `x = 2^40`, `y = 0`.
    let bounds = ProgramBounds::new(Array1::zeros(2), Array1::from_elem(2, f64::INFINITY)).unwrap();
    let mut program = LinearProgram::new(array![-1.0, 0.0], bounds).unwrap();
    let small = 2.0_f64.powi(-40);
    program.constraints = LinearConstraints::new(
        array![[small, 1.0], [-1.0, 1.0]],
        array![1.0, 0.0],
        ndarray::Array2::zeros((0, 2)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
    assert!(result.success);
    assert_eq!(result.point, array![2.0_f64.powi(40), 0.0]);
    assert_eq!(result.objective_value, Some(-(2.0_f64.powi(40))));
    assert_eq!(result.evidence.dual_lower_bound, Some(-(2.0_f64.powi(40))));
}

/// A guarded simplex optimum must meet each caller row within that row's own scale.
#[test]
fn simplex_guarded_optimum_must_meet_each_row_within_its_own_scale() {
    // No point meets both rows. The pivot floor hides the first row, so the guarded tableau stops at `[0, 1]`,
    // inside the width-scaled allowance but outside the row's own scale `1e-10 * 2^-38`.
    let bounds = ProgramBounds::new(Array1::zeros(2), Array1::from_elem(2, f64::INFINITY)).unwrap();
    let mut program = LinearProgram::new(array![0.0, 1.0], bounds).unwrap();
    program.constraints = LinearConstraints::new(
        array![[2.0, 2.0_f64.powi(-38)]],
        array![0.0],
        array![[0.0, 5.0]],
        array![5.0],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Infeasible, "{result:?}");
    assert!(!result.success);
    assert!(result.infeasibility_certificate.is_some());
    assert!(
        result
            .message
            .contains("The plain tableau gave this result"),
        "{}",
        result.message
    );

    // The width `2^1022` would round both the violation and the own scale `2^-100` of this row to zero.
    // The guarded run must reject `[0, 1]`; only the plain tableau, whose row scaling also loses
    // the coefficient, may then return `Optimal`.
    program.bounds =
        ProgramBounds::new(Array1::zeros(2), array![2.0_f64.powi(1022), f64::INFINITY]).unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0, 2.0_f64.powi(-100)]],
        array![0.0],
        array![[0.0, 5.0]],
        array![5.0],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(
        result.status != OptimizationStatus::Optimal
            || (result
                .message
                .contains("The plain tableau gave this result")
                && result.message.contains("the row's own scale")),
        "{result:?}"
    );
}

/// The simplex dual bound survives the deletion of a redundant row after artificial-basis cleanup.
#[test]
fn simplex_dual_bound_survives_deleting_a_redundant_row() {
    // The third row is twice the first row; the tableau position of the deleted row does not name the redundant model row.
    let mut program = equality_feasibility_program(
        array![[1.0, -1.0, 3.0], [2.0, 2.0, 0.0], [2.0, -2.0, 6.0]],
        array![1.0, 8.0, 2.0],
        ProgramBounds::new(Array1::zeros(3), array![4.0, 5.0, 2.0]).unwrap(),
    );
    program.linear = array![1.0, -3.0, 0.0];
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
    assert!((result.objective_value.unwrap() + 12.0).abs() < 1e-9);
    assert!((result.evidence.dual_lower_bound.unwrap() + 12.0).abs() < 1e-9);
}

/// A simplex infeasibility certificate must hold on the caller rows, not only on the rounded tableau rows.
#[test]
fn simplex_infeasibility_needs_a_certificate_that_holds_on_the_caller_rows() {
    // The first model has the exact solution `[2^20, 2^20]`; its multipliers leave the coefficient `2^-54`.
    // The second model moves the third right-hand side by one and is truly infeasible.
    let rows = array![[1.0, 1.0], [1.0, 2.0], [2.0, 3.0]];
    let bounds = ProgramBounds::unbounded(2).unwrap();
    let options = SimplexOptions::default();
    let feasible = equality_feasibility_program(
        rows.clone(),
        array![2097152.0, 3145728.0, 5242880.0],
        bounds.clone(),
    );
    let uncertain = solve_linear_program(&feasible, &options).unwrap();
    assert_eq!(uncertain.status, OptimizationStatus::NumericalError);
    assert!(uncertain.infeasibility_certificate.is_none());
    let impossible =
        equality_feasibility_program(rows, array![2097152.0, 3145728.0, 5242881.0], bounds);
    let proven = solve_linear_program(&impossible, &options).unwrap();
    assert_eq!(proven.status, OptimizationStatus::Infeasible);
    assert!(proven.infeasibility_certificate.unwrap().contradiction > 0.0);
}

/// A distant exactly feasible point is not reported infeasible when a coefficient remainder lies inside its error bound.
#[test]
fn simplex_distant_feasible_point_is_not_reported_infeasible() {
    // The Phase-I point cannot bound a coordinate without a bound in the descending direction.
    let (first, second) = (8.0 + 2.0_f64.powi(-49), 5.0 + 2.0_f64.powi(-50));
    let cases = [
        (
            array![[8.0, first], [5.0, second]],
            ProgramBounds::unbounded(2).unwrap(),
        ),
        (
            array![[-8.0, first], [-5.0, second]],
            ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY]).unwrap(),
        ),
    ];
    for (rows, bounds) in cases {
        let program = equality_feasibility_program(rows, array![8.0, 4.0], bounds);
        let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
        assert_eq!(
            result.status,
            OptimizationStatus::NumericalError,
            "{result:?}"
        );
    }
}

/// General real rows keep their simplex infeasibility proof on nonnegative coordinates.
#[test]
fn simplex_real_rows_keep_their_infeasibility_proof_on_nonnegative_coordinates() {
    // Both coordinates end Phase I basic, so their coefficients cancel only to rounding level,
    // and the coefficient margin gives them a sign that points to the finite lower bound.
    let program = equality_feasibility_program(
        array![[0.1, 0.7], [0.3, 0.9], [0.4, 1.6]],
        array![1.0, 2.0, 5.0],
        ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY]).unwrap(),
    );
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Infeasible, "{result:?}");
}

/// A simplex ray with a zero slope is not reported unbounded.
#[test]
fn simplex_ray_with_a_zero_slope_is_not_reported_unbounded() {
    // The objective is `-(2 A[0] + A[1]) / 3`, so its minimum on `A x <= 0` is zero, and the direction `[1, 4, 2]` has zero slope.
    let mut program = LinearProgram::new(
        array![2.0, -1.0, 1.0],
        ProgramBounds::new(
            array![0.0, 0.0, 0.0],
            array![f64::INFINITY, f64::INFINITY, f64::INFINITY],
        )
        .unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[-2.0, 0.0, 1.0], [-2.0, 3.0, -5.0]],
        array![0.0, 0.0],
        ndarray::Array2::zeros((0, 3)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::NumericalError,
        "{result:?}"
    );
    assert!(result.unbounded_ray.is_none());
}

/// Large right-hand sides reach the exact simplex solution after artificial cleanup.
#[test]
fn simplex_large_right_sides_reach_the_exact_solution_after_cleanup() {
    // Rounding on these right-hand sides exceeds the absolute tolerance, so relative checks on the caller model must qualify `[2^24, 2^19]`.
    let program = equality_feasibility_program(
        array![[-4.0, 5.0], [5.0, 2.0], [4.0, 5.0]],
        array![-64487424.0, 84934656.0, 69730304.0],
        ProgramBounds::unbounded(2).unwrap(),
    );
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
    assert!((result.point[0] - 2.0_f64.powi(24)).abs() < 1e-3);
    assert!((result.point[1] - 2.0_f64.powi(19)).abs() < 1e-3);
}

/// Quadratic feasibility repair does not report the feasible model with solution `[2^20, 2^20]` as infeasible.
#[test]
fn quadratic_repair_does_not_report_a_feasible_model_as_infeasible() {
    let mut program = QuadraticProgram::new(
        array![[1.0, 0.0], [0.0, 1.0]],
        array![0.0, 0.0],
        ProgramBounds::unbounded(2).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        array![],
        array![[1.0, 2.0], [3.0, 9.0], [4.0, 11.0]],
        array![3145728.0, 12582912.0, 15728640.0],
    )
    .unwrap();
    let result = solve_quadratic_program(
        &program,
        array![0.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::NumericalError,
        "{result:?}"
    );
    assert!(
        result
            .preparation_result
            .unwrap()
            .infeasibility_certificate
            .is_none()
    );
}

/// The simplex shift keeps its sum correction when the fixed bounds lie near the floating-point limit.
#[test]
fn simplex_shift_near_the_range_limit_keeps_its_sum_correction() {
    let fixed = array![1.0, 1e308, -1e308];
    let program = equality_feasibility_program(
        array![[1.0, 1.0, 1.0]],
        array![1.0],
        ProgramBounds::new(fixed.clone(), fixed).unwrap(),
    );
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
}

/// The simplex shift keeps small products when large products cancel, in both coordinate orders.
#[test]
fn simplex_shift_keeps_small_products_when_large_products_cancel() {
    // Sequential subtraction gives `1 - 1e16 + 1e16 - 1 = -1`, although the shifted right-hand side is zero.
    for fixed in [array![1e16, -1e16, 1.0], array![1.0, 1e16, -1e16]] {
        let program = equality_feasibility_program(
            array![[1.0, 1.0, 1.0]],
            array![1.0],
            ProgramBounds::new(fixed.clone(), fixed.clone()).unwrap(),
        );
        let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
        assert_eq!(result.status, OptimizationStatus::Optimal, "{result:?}");
        assert_eq!(result.point, fixed);
    }
}

/// A simplex history step is the ratio of the selected row, not the minimum ratio.
#[test]
fn simplex_history_step_is_the_ratio_of_the_selected_row() {
    // The ratios of `x <= 1.05` and `x <= 1` tie within the tolerance 0.1, so Dantzig selects the first row.
    let bounds = ProgramBounds::new(array![0.0], array![f64::INFINITY]).unwrap();
    let mut program = LinearProgram::new(array![-1.0], bounds).unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0], [1.0]],
        array![1.05, 1.0],
        ndarray::Array2::zeros((0, 1)),
        array![],
    )
    .unwrap();
    let options = SimplexOptions {
        feasibility_tolerance: 0.1,
        ..SimplexOptions::default()
    };
    let result = solve_linear_program(&program, &options).unwrap();
    assert_eq!(result.point, array![1.05]);
    assert_eq!(result.history[0].step_size, 1.05);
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

/// The Householder `tangent_basis` reaches the qualified optimum, tight rows, and multipliers of the default basis.
#[test]
fn quadratic_householder_tangent_basis_reaches_the_default_optimum() {
    // The iteration counts can differ by rounding, so the test does not compare them.
    let target = array![2.0, 1.0, -1.0, 3.0];
    let mut program = QuadraticProgram::new(
        ndarray::Array2::eye(4),
        target.mapv(|value| -2.0 * value),
        ProgramBounds::new(Array1::from_elem(4, -1.0), Array1::from_elem(4, 2.0)).unwrap(),
    )
    .unwrap();
    program.constant = target.dot(&target);
    program.constraints = LinearConstraints::new(
        array![[1.0, -1.0, 0.0, 0.0]],
        array![0.5],
        array![[1.0, 1.0, 1.0, 1.0]],
        array![3.0],
    )
    .unwrap();
    let results = [TangentBasis::GramSchmidt, TangentBasis::Householder].map(|tangent_basis| {
        let options = ActiveSetOptions {
            tangent_basis,
            ..ActiveSetOptions::default()
        };
        solve_quadratic_program(&program, Array1::zeros(4).view(), &options).unwrap()
    });
    for result in &results {
        assert!(result.success, "{}: {:?}", result.message, result.evidence);
        assert_eq!(result.status, OptimizationStatus::Optimal);
    }
    let [default, householder] = &results;
    assert_eq!(default.active_inequalities, householder.active_inequalities);
    assert!(
        (&default.point - &householder.point)
            .iter()
            .all(|value| value.abs() < 1e-12),
        "{:?} against {:?}",
        default.point,
        householder.point
    );
    assert!(
        (&default.inequality_multipliers - &householder.inequality_multipliers)
            .iter()
            .chain((&default.equality_multipliers - &householder.equality_multipliers).iter())
            .all(|value| value.abs() < 1e-10)
    );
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

/// A rounded affine origin gives a linear ray, and the quadratic solver, which needs an exact origin, stays unclassified.
#[test]
fn rounded_affine_origin_gives_a_linear_ray_and_an_unclassified_quadratic() {
    // A rounded solution of `3 x1 = 1` is feasible only within rounding.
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
    let linear_result = solve_linear_program(&linear, &SimplexOptions::default()).unwrap();
    assert_eq!(
        linear_result.status,
        OptimizationStatus::Unbounded,
        "{linear_result:?}"
    );
    assert!(linear_result.unbounded_ray.is_some());
    let quadratic_result = solve_quadratic_program(
        &quadratic,
        array![1.0 / 3.0, 0.0].view(),
        &ActiveSetOptions::default(),
    )
    .unwrap();
    assert_eq!(
        quadratic_result.status,
        OptimizationStatus::NumericalError,
        "{quadratic_result:?}"
    );
    assert_eq!(quadratic_result.feasible, Some(true));
    assert!(!quadratic_result.success);
    assert!(quadratic_result.unbounded_ray.is_none());
}

/// The quadratic solver certifies an epigraph vertex whose second-to-last coordinate has a column near `1e-10`.
#[test]
fn quadratic_program_certifies_vertex_with_tiny_coordinate_column() {
    // The working-set test once compared whole-vector rounding with this tiny coordinate scale,
    // and the singular-value multiplier solve lost the small singular direction of nearly dependent rows.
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

/// Active-set acceptance applies the final small correction from a start inside the stationarity tolerance.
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

/// The ray check refuses a direction whose row slope lies within rounding.
#[test]
fn ray_check_refuses_a_rounding_level_row_slope() {
    // The free equalities are independent and force `x = 0`; a ray goes to any distance, so a rounding-level slope grows without limit.
    let mut program =
        LinearProgram::new(array![-1.0, 0.0], ProgramBounds::unbounded(2).unwrap()).unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        array![],
        array![[1.0, 1.0 + f64::EPSILON], [1.0, 1.0]],
        array![0.0, 0.0],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_ne!(result.status, OptimizationStatus::Unbounded, "{result:?}");
}

/// The ray check refuses a direction when an absolute product sum overflows to an infinite error bound.
#[test]
fn ray_check_refuses_an_overflowing_row_sum() {
    let mut program =
        LinearProgram::new(array![-1.0, 0.0], ProgramBounds::unbounded(2).unwrap()).unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        array![],
        array![[1e308, 1e308], [1e308, 1e308_f64.next_up()]],
        array![0.0, 0.0],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_ne!(result.status, OptimizationStatus::Unbounded, "{result:?}");
}

/// The simplex retention controls keep the pivots, the pivot count, and the result, and the cap keeps the newest records.
#[test]
fn simplex_retention_controls_keep_the_result_and_the_pivot_count() {
    // A full budget takes an artificial-cleanup pivot of Phase I and one Phase II pivot.
    for lower in [array![0.0, 0.0], array![f64::NEG_INFINITY, 0.0]] {
        let mut program = LinearProgram::new(
            array![0.0, -1.0],
            ProgramBounds::new(lower.clone(), array![f64::INFINITY, 1.0]).unwrap(),
        )
        .unwrap();
        program.constraints = LinearConstraints::new(
            ndarray::Array2::zeros((0, 2)),
            array![],
            array![[-1.0, 0.0]],
            array![0.0],
        )
        .unwrap();
        for max_iterations in [1, 2, 100] {
            let defaults = SimplexOptions {
                max_iterations,
                ..SimplexOptions::default()
            };
            let reference = solve_linear_program(&program, &defaults).unwrap();
            assert_eq!(reference.history.len(), reference.n_iterations, "{lower}");
            for record in &reference.history {
                let tableau = record
                    .tableau
                    .as_ref()
                    .expect("default records keep tableaus");
                assert_eq!(tableau.nrows(), record.basis.len() + 1, "{lower}");
            }
            for (control, options) in [
                (
                    "retain_tableau=false",
                    SimplexOptions {
                        retain_tableau: false,
                        ..defaults.clone()
                    },
                ),
                (
                    "history_limit=0",
                    SimplexOptions {
                        history_limit: Some(0),
                        ..defaults.clone()
                    },
                ),
                (
                    "history_limit=1",
                    SimplexOptions {
                        history_limit: Some(1),
                        ..defaults.clone()
                    },
                ),
            ] {
                let result = solve_linear_program(&program, &options).unwrap();
                let case = format!("{lower} budget {max_iterations} {control}");
                assert_eq!(result.status, reference.status, "{case}");
                assert_eq!(result.point, reference.point, "{case}");
                assert_eq!(result.objective_value, reference.objective_value, "{case}");
                assert_eq!(result.n_iterations, reference.n_iterations, "{case}");
                assert_eq!(
                    result.phase_one_iterations, reference.phase_one_iterations,
                    "{case}"
                );
                match options.history_limit {
                    Some(0) => assert!(result.history.is_empty(), "{case}"),
                    Some(_) => {
                        assert_eq!(result.history.len(), 1, "{case}");
                        assert_eq!(result.history[0].iteration, result.n_iterations, "{case}");
                    }
                    None => {
                        assert_eq!(result.history.len(), result.n_iterations, "{case}");
                        assert!(result.history.iter().all(|r| r.tableau.is_none()), "{case}");
                    }
                }
            }
        }
    }
}

/// A representable simplex multiplier stays finite at extreme scales, and an unrepresentable one never gives success.
#[test]
fn simplex_multipliers_at_extreme_scales_are_finite_or_unavailable() {
    // The first program has the multipliers `[2, -1]`, although a tableau weight times the objective scale `1e308` overflows.
    // The second program has the multiplier `1e310`, beyond the floating-point range.
    let mut program = LinearProgram::new(
        array![-1e308, 1e308],
        ProgramBounds::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        ndarray::Array2::zeros((0, 2)),
        array![],
        array![[1e308, 0.0], [1e308, 1e308]],
        array![0.0, 0.0],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.equality_multipliers.len(), 2, "{result:#?}");
    for (actual, wanted) in result.equality_multipliers.iter().zip([2.0, -1.0]) {
        assert!(
            (actual - wanted).abs() <= 1e-12 * wanted.abs(),
            "{actual} != {wanted}: {result:#?}"
        );
    }

    let mut program = LinearProgram::new(
        array![-1.0],
        ProgramBounds::new(array![0.0], array![2.0]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[1e-310]],
        array![1e-310],
        ndarray::Array2::zeros((0, 1)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(!result.inequality_multipliers[0].is_finite(), "{result:#?}");
    assert!(!result.success, "{result:#?}");
}

/// An unblocked improving column stays material when the objective scale overflows the gain tolerance.
#[test]
fn simplex_keeps_an_unblocked_column_material_under_a_subnormal_objective() {
    // The direction `[1, 1]` lowers the objective without a limit, so no optimum exists.
    let mut program = LinearProgram::new(
        array![-1e-309, 1e-309 - 5e-324],
        ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY]).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[1.0, -1.0]],
        array![1.0],
        ndarray::Array2::zeros((0, 2)),
        array![],
    )
    .unwrap();
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_ne!(result.status, OptimizationStatus::Optimal, "{result:?}");
}

/// A budget that ends after a certificate pivot lets the endpoint checks decide the status.
#[test]
fn simplex_certificate_pivot_budget_end_reaches_the_endpoint_checks() {
    let mut program = LinearProgram::new(
        array![-7.5e-11, -7.5e-11, 1.0],
        ProgramBounds::new(Array1::zeros(3), Array1::ones(3)).unwrap(),
    )
    .unwrap();
    program.constraints = LinearConstraints::new(
        array![[1e-5, -1.0, 0.0]],
        array![1e-5],
        ndarray::Array2::zeros((0, 3)),
        array![],
    )
    .unwrap();
    let options = SimplexOptions {
        max_iterations: 1,
        ..SimplexOptions::default()
    };
    let result = solve_linear_program(&program, &options).unwrap();
    assert_eq!(
        result.status,
        OptimizationStatus::NumericalError,
        "{result:?}"
    );
}
