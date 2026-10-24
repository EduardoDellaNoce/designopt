//! Check complete callback program workflows, source-domain probes, separate counts, and failed-validation handling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::Cell, collections::BTreeMap};

use designopt_core::Result;
use designopt_point::coefficients::{CoefficientProbeOptions, FunctionEvaluation};
use designopt_point::programming::{
    ActiveSetOptions, CallbackProgramOptions, ProgramBounds, SimplexOptions,
    solve_linear_program_callbacks, solve_quadratic_program_callbacks,
};
use ndarray::{Array2, ArrayView2, array};

/// Solve the requested [10,20] fixture while independently observing every submitted objective and constraint row.
#[test]
fn bounded_callback_programs_reach_the_analytic_constraint_and_count_all_model_work() {
    for quadratic in [false, true] {
        for validate in [false, true] {
            let mut observed_objective = (0, 0);
            let mut observed_constraints = (0, 0);
            let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
                assert!(points.nrows() <= 1);
                assert!(points.iter().all(|x| (10.0..=20.0).contains(x)));
                observed_objective.0 += points.nrows();
                observed_objective.1 += 1;
                Ok(FunctionEvaluation::single(Array2::from_shape_fn(
                    (points.nrows(), 1),
                    |(i, _)| {
                        if quadratic {
                            (points[(i, 0)] - 20.0).powi(2)
                        } else {
                            -points[(i, 0)]
                        }
                    },
                )))
            };
            let mut constraints = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
                assert!(points.nrows() <= 1);
                assert!(points.iter().all(|x| (10.0..=20.0).contains(x)));
                observed_constraints.0 += points.nrows();
                observed_constraints.1 += 1;
                Ok(FunctionEvaluation {
                    values: vec![points.to_owned() - 18.0, Array2::zeros((points.nrows(), 0))],
                    metadata: BTreeMap::new(),
                })
            };
            let bounds = ProgramBounds::new(array![10.0], array![20.0]).unwrap();
            let options = CallbackProgramOptions {
                validate_model: validate,
                probes: CoefficientProbeOptions {
                    batch_size: 1,
                    ..Default::default()
                },
                ..Default::default()
            };
            let (solution, objective_counts, constraint_counts, validation) = if quadratic {
                let result = solve_quadratic_program_callbacks(
                    &mut objective,
                    Some(&mut constraints),
                    array![15.0].view(),
                    &bounds,
                    &options,
                    &ActiveSetOptions::default(),
                )
                .unwrap();
                (
                    result.solver_result.unwrap(),
                    result.recovery.objective_evidence.counts,
                    result.recovery.constraint_evidence.unwrap().counts,
                    result.recovery.validation,
                )
            } else {
                let result = solve_linear_program_callbacks(
                    &mut objective,
                    Some(&mut constraints),
                    array![15.0].view(),
                    &bounds,
                    &options,
                    &SimplexOptions::default(),
                )
                .unwrap();
                (
                    result.solver_result.unwrap(),
                    result.recovery.objective_evidence.counts,
                    result.recovery.constraint_evidence.unwrap().counts,
                    result.recovery.validation,
                )
            };
            assert!(solution.success, "{solution:?}");
            assert!((solution.point[0] - 18.0).abs() < 1e-8);
            assert!(
                (solution.objective_value.unwrap() - if quadratic { 4.0 } else { -18.0 }).abs()
                    < 1e-8
            );
            let objective_validation = validation.as_ref().map_or((0, 0), |v| {
                (v.objective.counts.rows, v.objective.counts.batches)
            });
            let constraint_validation = validation.as_ref().map_or((0, 0), |v| {
                let c = v.constraints.as_ref().unwrap();
                (c.counts.rows, c.counts.batches)
            });
            assert_eq!(
                observed_objective,
                (
                    objective_counts.rows + objective_validation.0,
                    objective_counts.batches + objective_validation.1
                )
            );
            assert_eq!(
                observed_constraints,
                (
                    constraint_counts.rows + constraint_validation.0 + 1,
                    constraint_counts.batches + constraint_validation.1 + 1
                )
            );
            assert_eq!(validation.is_some(), validate);
            assert!(validation.is_none_or(|v| v.passed));
        }
    }
}

/// An unchecked interpolant must not certify a candidate whose real nonlinear residual is positive.
#[test]
fn callback_candidate_qualification_rejects_a_false_model_optimum_and_counts_its_row() {
    for quadratic in [false, true] {
        let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(
                points.mapv(|x| if quadratic { (x - 2.0).powi(2) } else { -x }),
            ))
        };
        let mut observed_rows = 0;
        let mut constraints = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            observed_rows += points.nrows();
            Ok(FunctionEvaluation {
                values: vec![
                    points.mapv(|x| 0.1 - (x - 1.0).powi(2)),
                    Array2::zeros((points.nrows(), 0)),
                ],
                metadata: BTreeMap::new(),
            })
        };
        let bounds = ProgramBounds::new(array![0.0], array![1.0]).unwrap();
        let options = CallbackProgramOptions {
            validate_model: false,
            ..Default::default()
        };
        let (solver, qualification, counts) = if quadratic {
            let result = solve_quadratic_program_callbacks(
                &mut objective,
                Some(&mut constraints),
                array![0.5].view(),
                &bounds,
                &options,
                &ActiveSetOptions::default(),
            )
            .unwrap();
            (
                result.solver_result.unwrap(),
                result.final_qualification.unwrap(),
                result.constraint_counts,
            )
        } else {
            let result = solve_linear_program_callbacks(
                &mut objective,
                Some(&mut constraints),
                array![0.5].view(),
                &bounds,
                &options,
                &SimplexOptions::default(),
            )
            .unwrap();
            (
                result.solver_result.unwrap(),
                result.final_qualification.unwrap(),
                result.constraint_counts,
            )
        };
        assert!((solver.point[0] - 0.8).abs() < 1e-9);
        assert_eq!(
            solver.status,
            designopt_point::OptimizationStatus::Infeasible
        );
        assert!(!solver.success && !qualification.feasible);
        assert_eq!(solver.feasible, Some(false));
        assert!((qualification.inequality[0] - 0.06).abs() < 1e-9);
        assert_eq!(counts.rows, 3);
        assert_eq!(counts.batches, 2);
        assert_eq!(observed_rows, counts.rows);
    }
}

/// A callback-program tolerance of zero is invalid even when sampled validation is disabled.
#[test]
fn callback_validation_controls_fail_before_model_work() {
    let mut rows = 0;
    let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        rows += points.nrows();
        Ok(FunctionEvaluation::single(-points.to_owned()))
    };
    let bounds = ProgramBounds::new(array![0.0], array![1.0]).unwrap();
    for validate_model in [false, true] {
        let options = CallbackProgramOptions {
            validation_tolerance: 0.0,
            validate_model,
            ..Default::default()
        };
        assert!(
            solve_linear_program_callbacks(
                &mut objective,
                None,
                array![0.5].view(),
                &bounds,
                &options,
                &SimplexOptions::default()
            )
            .is_err()
        );
        assert!(
            solve_quadratic_program_callbacks(
                &mut objective,
                None,
                array![0.5].view(),
                &bounds,
                &options,
                &ActiveSetOptions::default()
            )
            .is_err()
        );
    }
    assert_eq!(rows, 0);
}

/// Failed independent polynomial checks retain their evidence and prevent any native program solve.
#[test]
fn nonpolynomial_callbacks_fail_optional_validation_without_false_solver_success() {
    let bounds = ProgramBounds::new(array![0.0], array![2.0]).unwrap();
    for validate in [true, false] {
        let options = CallbackProgramOptions {
            validate_model: validate,
            ..Default::default()
        };
        let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(points.mapv(f64::sin)))
        };
        let linear = solve_linear_program_callbacks(
            &mut objective,
            None,
            array![1.0].view(),
            &bounds,
            &options,
            &SimplexOptions::default(),
        )
        .unwrap();
        assert_eq!(linear.solver_result.is_some(), !validate);
        if let Some(check) = linear.recovery.validation {
            assert!(!check.passed);
            assert!(!check.objective.passed);
        }
        let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(
                points.mapv(|x| 1e10 + (x - 0.25).powi(4)),
            ))
        };
        let quadratic = solve_quadratic_program_callbacks(
            &mut objective,
            None,
            array![1.0].view(),
            &bounds,
            &options,
            &ActiveSetOptions::default(),
        )
        .unwrap();
        assert_eq!(quadratic.solver_result.is_some(), !validate);
        if let Some(check) = quadratic.recovery.validation {
            assert!(!check.passed);
        }
    }
}

/// A fixed physical variable needs only the center recovery row and retains its literal solution after validation.
#[test]
fn fully_fixed_callback_programs_keep_their_restricted_domain() {
    for fixed in [7.0, f64::from_bits(1)] {
        let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            assert!(points.iter().all(|&x| x == fixed));
            Ok(FunctionEvaluation::single(points.mapv(|x| x * x)))
        };
        let result = solve_quadratic_program_callbacks(
            &mut objective,
            None,
            array![fixed].view(),
            &ProgramBounds::new(array![fixed], array![fixed]).unwrap(),
            &CallbackProgramOptions::default(),
            &ActiveSetOptions::default(),
        )
        .unwrap();
        assert_eq!(result.recovery.objective_evidence.counts.rows, 1);
        assert_eq!(result.recovery.program.quadratic, array![[0.0]]);
        assert_eq!(result.recovery.program.linear, array![0.0]);
        let solution = result.solver_result.unwrap();
        assert!(solution.success, "{solution:?}");
        assert_eq!(solution.point, array![fixed]);
        assert_eq!(solution.objective_value, Some(fixed * fixed));
    }
}

/// Invalid starting points and malformed scalar objective groups fail before a coefficient solve can claim success.
#[test]
fn callback_programs_enforce_initial_design_and_objective_schema() {
    let bounds = ProgramBounds::new(array![10.0], array![20.0]).unwrap();
    let calls = Cell::new(0);
    let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        calls.set(calls.get() + 1);
        Ok(FunctionEvaluation::single(Array2::zeros((
            points.nrows(),
            2,
        ))))
    };
    assert!(
        solve_linear_program_callbacks(
            &mut objective,
            None,
            array![0.0].view(),
            &bounds,
            &CallbackProgramOptions::default(),
            &SimplexOptions::default()
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    assert!(
        solve_linear_program_callbacks(
            &mut objective,
            None,
            array![15.0].view(),
            &bounds,
            &CallbackProgramOptions::default(),
            &SimplexOptions::default()
        )
        .is_err()
    );
    assert!(calls.get() > 0);
}

/// Independent validation rejects nonlinear constraint residuals even when the scalar objective is affine.
#[test]
fn nonlinear_constraint_validation_blocks_the_coefficient_solve() {
    let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        Ok(FunctionEvaluation::single(-points.to_owned()))
    };
    let mut constraints = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
        Ok(FunctionEvaluation {
            values: vec![
                points.mapv(|x| x * x - 0.5),
                Array2::zeros((points.nrows(), 0)),
            ],
            metadata: BTreeMap::new(),
        })
    };
    let result = solve_linear_program_callbacks(
        &mut objective,
        Some(&mut constraints),
        array![0.5].view(),
        &ProgramBounds::new(array![0.0], array![1.0]).unwrap(),
        &CallbackProgramOptions::default(),
        &SimplexOptions::default(),
    )
    .unwrap();
    assert!(result.solver_result.is_none());
    let validation = result.recovery.validation.unwrap();
    assert!(validation.objective.passed);
    assert!(!validation.passed);
    assert!(!validation.constraints.unwrap().passed);
}

/// A constraint callback cannot exchange inequality/equality columns between recovery and validation.
#[test]
fn constraint_group_widths_remain_fixed_between_recovery_and_validation() {
    for validate_model in [true, false] {
        let mut objective = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            Ok(FunctionEvaluation::single(points.to_owned()))
        };
        let mut calls = 0;
        let mut constraints = |points: ArrayView2<'_, f64>| -> Result<FunctionEvaluation> {
            calls += 1;
            Ok(FunctionEvaluation {
                values: vec![
                    Array2::zeros((points.nrows(), usize::from(calls == 1))),
                    Array2::zeros((points.nrows(), usize::from(calls > 1))),
                ],
                metadata: BTreeMap::new(),
            })
        };
        assert!(
            solve_linear_program_callbacks(
                &mut objective,
                Some(&mut constraints),
                array![0.5].view(),
                &ProgramBounds::new(array![0.0], array![1.0]).unwrap(),
                &CallbackProgramOptions {
                    validate_model,
                    ..Default::default()
                },
                &SimplexOptions::default(),
            )
            .is_err()
        );
    }
}
