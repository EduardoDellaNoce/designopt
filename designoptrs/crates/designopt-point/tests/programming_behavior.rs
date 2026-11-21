//! Qualify native linear and convex quadratic results against analytic coefficient models.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, PivotRule, ProgramBounds, QuadraticProgram,
    SimplexOptions, TangentBasis, solve_linear_program, solve_quadratic_program,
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

/// Reject a tiny-box model that violates an original row by a material fraction of the coordinate width.
/// Inputs are equality and inequality versions of an impossible one-variable model on [0, 1e-12].
/// Return no value. The bound width scales the row, so Phase I keeps a unit-sized artificial sum.
/// Assertions require an infeasible status, a separating certificate, and a failed primal residual.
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
            result.status,
            OptimizationStatus::Infeasible,
            "equality={equality}: {result:?}"
        );
        assert!(result.infeasibility_certificate.is_some());
        assert!(result.evidence.primal_residual > options.feasibility_tolerance);
    }
}

/// Accept equation rounding that lies within the coordinate-width allowance.
/// Input is the zero-objective equation 49*x=1 on [0,1000], with a 1e-18 feasibility tolerance.
/// Return no value. Assertions require the rounded equation to pass final numerical feasibility.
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

/// Keep a finite feasible origin qualified when coordinate-scale sums and row values exceed the floating-point range.
/// Input is the zero objective with x1+x2<=1 on [-1e308,1e308]^2. The tableau origin is the lower corner.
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
    assert_eq!(result.point, array![-1e308, -1e308]);
    assert!(result.evidence.primal_residual.is_finite());
}

/// Protects against a regression to the split-everything simplex, which took 176 pivots on a 100-row, 50-variable
/// problem where DesignOptPy takes 89, and stopped at the default pivot limit before the optimum.
/// Input has a shifted coordinate on [2,3], a wide coordinate on [0,10], a free coordinate below 4, and x0+x1<=8.
/// The tableau works per full bound width, so Dantzig enters the wide coordinate first.
/// The nonzero lower bound needs no Phase I, because it is the tableau origin. Multipliers stay in caller units.
#[test]
fn simplex_pivots_in_scaled_shifted_coordinates_and_reports_caller_units() {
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
/// Inputs are the rows, the right-hand sides, and the bounds. Output is the complete linear program.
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

/// Protects against a false optimum at a stopped basis without dual evidence.
/// Input is `min -1e-11 * x1 + x2` with `x1 <= x3` and `x >= 0`, so `x = t * [1, 0, 1]` is unbounded with slope `-1e-11`.
/// The slope of `x1` lies below the relative cost threshold, and the degenerate row `x1 - x3 <= 0` gives it a zero step.
/// The basis therefore stops at the origin, where no finite dual lower bound exists.
#[test]
fn simplex_requires_a_verified_dual_bound_to_claim_an_optimum() {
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

/// Protects against a `NumericalError` from rounding-level pivots on a degenerate barycentric distance program.
/// Input is the program of region geometry: nonnegative weights `w` of four target vertices with `sum(w) = 1`,
/// and the L-infinity distance `t` from the source `[0.807927970867, 0.828146393507]` to the weighted point.
/// The source lies about `1e-6` from a target vertex. Rational arithmetic gives the distance `7.4202298256e-7`.
/// Without the pivot tolerance, rounding-level pivots damage the tableau, and the endpoint checks refuse the point.
#[test]
fn simplex_pivot_tolerance_solves_a_degenerate_distance_program() {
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

/// Protects against a pivot on a rounding-level tableau entry, which stopped this unbounded model at a false basis.
/// Input has `x = t * [1, 2, 9]` feasible with objective `-51 * t`, so the model is unbounded.
/// Without the pivot tolerance, the third pivot divides by rounding and stops the tableau at the origin without dual evidence.
#[test]
fn simplex_pivot_tolerance_keeps_the_unbounded_ray() {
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

/// Protects against a lost optimum when the pivot tolerance hides a true small blocking entry.
/// Input is `min -x` with `x, y >= 0`, `2^-40 x + y <= 1`, and `-x + y <= 0`. The optimum is `x = 2^40`, `y = 0`.
/// The column of `x` is `[2^-40, -1]`, so the pivot floor `1e-11` hides its only blocking row, and the guarded
/// tableau proposes a ray that the first row refuses. The plain fallback tableau must still reach the optimum.
#[test]
fn simplex_pivot_tolerance_keeps_a_true_small_blocking_entry() {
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

/// Protects against a guarded `Optimal` at a point that violates a caller row by its whole own scale.
/// Input is `min y` with `x, y >= 0`, `2 x + 2^-38 y <= 0`, and `5 y = 5`. No point meets both rows.
/// The column of `y` is `[2^-39, 1]` after row scaling, so the pivot floor `1e-11` hides the first row, and the
/// guarded tableau stops at `[0, 1]`. That point violates the first row by `2^-38`, which is inside the width-scaled
/// allowance `1e-10 * (2 * 1 + 2^-38 * 2)`, but the guarded result must meet the row's own scale `1e-10 * 2^-38`.
/// The plain fallback tableau must then certify `Infeasible`.
///
/// The extreme-range variant protects against an own-scale check that a coordinate width erases by underflow.
/// Input is the same program with `x <= 2^1022` and the first row `x + 2^-100 y <= 0`, which is also infeasible.
/// The guarded tableau again stops at `[0, 1]`, which violates the row by its whole own scale `2^-100`.
/// A check that divides this row by the width `2^1022` rounds both the violation and the own scale to zero.
/// The guarded run must reject the point. The plain tableau then runs. Its row scaling also rounds the coefficient
/// `2^-100 * 1 / 2^1022` to zero, and the width-scaled allowance of a plain result accepts `[0, 1]`.
/// So an `Optimal` result is allowed here only from the plain tableau, after the guarded own-scale rejection.
#[test]
fn simplex_guarded_optimum_must_meet_each_row_within_its_own_scale() {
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

/// Protects against a false `NumericalError` from a dual solve that dropped the wrong model row after artificial-basis cleanup.
/// Input has a third row that is twice the first row. The optimum is `x = [0, 4, 5/3]` with objective -12.
/// The tableau position of the deleted row does not name the redundant model row, so the solve must keep all model rows.
#[test]
fn simplex_dual_bound_survives_deleting_a_redundant_row() {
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

/// Protects against a false `Infeasible` from a certificate that only holds in the rounded tableau rows.
/// The first input has the exact solution `[2^20, 2^20]`. Its multipliers leave the coefficient `2^-54`, and the combined right-hand side is positive.
/// The second input is the same model with the third right-hand side moved by one, which is truly infeasible, so the check must not reject every large model.
#[test]
fn simplex_infeasibility_needs_a_certificate_that_holds_on_the_caller_rows() {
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

/// Protects against a false `Infeasible` from a coefficient remainder inside its error bound.
/// `[-2^52, 2^52]` satisfies both free-coordinate equations exactly, and `[2^52, 2^52]` satisfies the mirrored `x >= 0` equations.
/// The Phase-I point cannot bound a coordinate without a bound in the descending direction.
#[test]
fn simplex_distant_feasible_point_is_not_reported_infeasible() {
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

/// Protects against an exact-sign rule that refuses every certificate on general real rows.
/// Both coordinates end Phase I basic, so their coefficients only cancel to rounding level.
/// The coefficient margin gives them a sign that points to the finite lower bound.
#[test]
fn simplex_real_rows_keep_their_infeasibility_proof_on_nonnegative_coordinates() {
    let program = equality_feasibility_program(
        array![[0.1, 0.7], [0.3, 0.9], [0.4, 1.6]],
        array![1.0, 2.0, 5.0],
        ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY]).unwrap(),
    );
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert_eq!(result.status, OptimizationStatus::Infeasible, "{result:?}");
}

/// Protects against a false `Unbounded` from a tableau column without a leaving row.
/// The objective equals `-(2 * A[0] + A[1]) / 3`, so its minimum is zero on `A x <= 0`. The proposed direction `[1, 4, 2]` has zero slope.
#[test]
fn simplex_ray_with_a_zero_slope_is_not_reported_unbounded() {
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

/// Protects against an absolute artificial-value limit that refuses a correct answer.
/// The rows have the exact solution `[2^24, 2^19]`. Rounding on these right-hand sides exceeds the absolute tolerance.
/// The final relative checks on the caller model qualify the point.
#[test]
fn simplex_large_right_sides_reach_the_exact_solution_after_cleanup() {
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

/// Protects against the same false `Infeasible` through quadratic feasibility repair.
/// Input is `Q = I`, a zero linear objective, and a start at zero, with the exact feasible point `[2^20, 2^20]`.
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

/// Protects against a shift sum that loses its small term near the floating-point limit.
/// Input fixes `[1, 1e308, -1e308]`, so `x1 + x2 + x3 = 1` holds exactly at the bounds.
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

/// Protects against a false `Infeasible` from a shift product lost to sequential subtraction.
/// Input fixes every coordinate, so `x1 + x2 + x3 = 1` holds exactly at the bounds, in both coordinate orders.
/// Sequential subtraction gives `1 - 1e16 + 1e16 - 1 = -1`, although the shifted right-hand side is zero.
#[test]
fn simplex_shift_keeps_small_products_when_large_products_cancel() {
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

/// Protects against a history step that reports the minimum ratio instead of the ratio of the selected row.
/// Input is `min -x`, `x >= 0`, `x <= 1.05`, then `x <= 1`, with a feasibility tolerance of 0.1.
/// The ratios tie within the tolerance, so Dantzig selects the first row and moves to 1.05.
#[test]
fn simplex_history_step_is_the_ratio_of_the_selected_row() {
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

/// Protects the `tangent_basis` option against a Householder tangent basis that misses the optimum of the default.
/// Input is the nearest point to `[2, 1, -1, 3]` in `[-1, 2]^4` with `x0 + x1 + x2 + x3 = 3` and `x0 - x1 <= 0.5`.
/// The working set holds the equality, the inequality, and bound rows, so both bases have a nontrivial tangent space.
/// Both choices must reach a qualified optimum with the same tight rows, point, and multipliers within rounding.
/// The iteration counts can differ by rounding, so the test does not compare them.
#[test]
fn quadratic_householder_tangent_basis_reaches_the_default_optimum() {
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

/// Protects against a refusal of a true linear ray, and keeps the exact origin rule of the quadratic solver.
/// A rounded solution of `3 * x1 = 1` is feasible within rounding, so the linear solver reports `Unbounded`.
/// The quadratic solver needs an exactly feasible origin, so it stays unclassified.
#[test]
fn rounded_affine_origin_gives_a_linear_ray_and_an_unclassified_quadratic() {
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

/// Protects against a false `Unbounded` from a direction whose row slope lies within rounding.
/// The free equalities `x1 + (1 + 2^-52) * x2 = 0`, `x1 + x2 = 0` are independent, so they force `x = 0`.
/// A ray goes to any distance, so a rounding-level slope grows without limit.
#[test]
fn ray_check_refuses_a_rounding_level_row_slope() {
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

/// Protects against a false `Unbounded` when an absolute product sum overflows, because an infinite error bound accepts any residual.
/// Free coordinates and `[[1e308, 1e308], [1e308, nextafter(1e308)]] * x = 0` force `x = 0`.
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

/// The three simplex retention controls keep the pivots, the pivot count, and the result, and the cap keeps the newest records.
///
/// The fixture is `min -x2` with `-x1 = 0`, `x1` in `[0, inf)` or `(-inf, inf)`, and `x2` in `[0, 1]`. A full budget
/// takes two pivots: an artificial-cleanup pivot of Phase I and one Phase II pivot. Budgets 1, 2, and 100 stop in
/// cleanup or reach the optimum. Each control is compared with the default run of the same budget:
/// `retain_tableau: false` keeps one record per pivot without tableaus, `history_limit: Some(0)` keeps no record,
/// and `history_limit: Some(1)` keeps only the newest record, whose iteration equals `n_iterations`.
/// The default records hold tableaus with one row more than their basis.
///
/// Regression: a retention control changes the pivots, the pivot count, or the result, or the cap keeps the wrong records.
#[test]
fn simplex_retention_controls_keep_the_result_and_the_pivot_count() {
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
///
/// First program: `min -1e308 x1 + 1e308 x2` with `1e308 x1 = 0`, `1e308 x1 + 1e308 x2 = 0` on `[0, 1]^2`. Its
/// caller-unit equality multipliers are `[2, -1]` (relative `1e-12`), although the product of a tableau weight and the
/// objective scale `1e308` overflows before the division by the row scale. Second program: `min -x` with
/// `1e-310 x <= 1e-310` on `[0, 2]`. Its multiplier `1e310` lies beyond the floating-point range, so it stays an
/// infinity and the result is not a success.
///
/// Regression: the conversion overflows for a representable multiplier, or an unrepresentable multiplier appears as a
/// finite value or with success.
#[test]
fn simplex_multipliers_at_extreme_scales_are_finite_or_unavailable() {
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
