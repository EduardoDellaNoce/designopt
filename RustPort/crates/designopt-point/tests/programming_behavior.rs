//! Qualify native linear and convex quadratic results against analytic coefficient models.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, ProgramBounds, QuadraticProgram,
    SimplexOptions, solve_linear_program, solve_quadratic_program,
};
use ndarray::{Array1, array};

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
    assert!(unbounded.feasible);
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
    let result = solve_linear_program(&program, &SimplexOptions::default()).unwrap();
    assert!(
        result.success,
        "{}: {:?}, x={:?}, history={:?}",
        result.message, result.evidence, result.point, result.history
    );
    assert!((result.objective_value.unwrap() + 1.0).abs() < 1e-9);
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
                assert!(result.feasible);
                assert_eq!(result.point[0], fixed);
            } else if repair_budget == 0 {
                assert!(!result.feasible);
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
                if epsilon <= 1e-9 {
                    assert!(result.feasible, "Finite-point tolerance remains separate.");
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
        assert!(result.feasible);
        assert!(!result.success);
        assert!(result.unbounded_ray.is_none());
    }
}
