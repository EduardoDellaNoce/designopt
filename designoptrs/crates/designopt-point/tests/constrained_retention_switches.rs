//! Protect the diagnostic retention switches of the constrained solvers: they drop evidence, never change the run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerSolver, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals, ConstraintTolerances,
    MovingAsymptotesOptions, NonlinearConstraints, PenaltyOptions, SlpOptions, SqpOptions,
    augmented_lagrangian, method_of_moving_asymptotes, penalty_barrier,
    sequential_linear_programming, sequential_quadratic_programming,
};
use designopt_point::gradient_methods::QuasiNewtonOptions;
use ndarray::{ArrayView1, array};

/// Name one retention switch, or none for the reference run.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Switch {
    Reference,
    RetainDerivatives,
    RetainInnerResults,
    HistoryLimit,
}

/// Name one constrained method of the fixtures.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    Slp,
    Sqp,
    Mma,
    AugmentedLagrangian,
    Penalty,
}

/// Run one method on its fixture with one retention switch off, and return every observed record.
fn run(
    method: Method,
    switch: Switch,
) -> Result<(ConstrainedOptimizationResult, Vec<ConstrainedIteration>)> {
    let mut seen = Vec::new();
    let mut observe = |record: &ConstrainedIteration| {
        seen.push(record.clone());
        false
    };
    let result = match method {
        Method::Slp | Method::Sqp | Method::Mma => {
            let mut objective =
                |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2));
            let mut callback = |x: ArrayView1<'_, f64>| {
                ConstraintResiduals::new(array![x[0] + x[1] - 1.0], array![])
            };
            let mut constraints = NonlinearConstraints::new(
                &mut callback,
                ConstraintTolerances::uniform(1, 0, 1e-6)?,
            )?;
            if method == Method::Mma {
                let options = MovingAsymptotesOptions {
                    retain_derivatives: switch != Switch::RetainDerivatives,
                    common: ConstrainedOptions {
                        history_limit: (switch == Switch::HistoryLimit).then_some(0),
                        ..MovingAsymptotesOptions::default().common
                    },
                    ..Default::default()
                };
                method_of_moving_asymptotes(
                    &mut objective,
                    array![0.2, 0.2].view(),
                    &PointBounds::new(array![0.0, 0.0], array![2.0, 2.0])?,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            } else if method == Method::Slp {
                let options = SlpOptions {
                    retain_derivatives: switch != Switch::RetainDerivatives,
                    common: ConstrainedOptions {
                        history_limit: (switch == Switch::HistoryLimit).then_some(0),
                        ..SlpOptions::default().common
                    },
                    ..Default::default()
                };
                sequential_linear_programming(
                    &mut objective,
                    array![0.0, 0.0].view(),
                    &PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            } else {
                let options = SqpOptions {
                    retain_derivatives: switch != Switch::RetainDerivatives,
                    common: ConstrainedOptions {
                        history_limit: (switch == Switch::HistoryLimit).then_some(0),
                        ..SqpOptions::default().common
                    },
                    ..Default::default()
                };
                sequential_quadratic_programming(
                    &mut objective,
                    array![0.0, 0.0].view(),
                    &PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            }
        }
        Method::AugmentedLagrangian | Method::Penalty => {
            let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
            let mut callback =
                |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 1.0]);
            let mut constraints = NonlinearConstraints::new(
                &mut callback,
                ConstraintTolerances::uniform(0, 1, 1e-6)?,
            )?;
            let bounds = PointBounds::new(array![-3.0], array![3.0])?;
            let inner = Some(ConstrainedInnerSolver::QuasiNewton(
                QuasiNewtonOptions::default(),
            ));
            if method == Method::Penalty {
                let options = PenaltyOptions {
                    inner_solver: inner,
                    retain_inner_results: switch != Switch::RetainInnerResults,
                    common: ConstrainedOptions {
                        history_limit: (switch == Switch::HistoryLimit).then_some(0),
                        ..PenaltyOptions::default().common
                    },
                    ..Default::default()
                };
                penalty_barrier(
                    &mut objective,
                    array![0.0].view(),
                    &bounds,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            } else {
                let options = AugmentedLagrangianOptions {
                    inner_solver: inner,
                    retain_inner_results: switch != Switch::RetainInnerResults,
                    common: ConstrainedOptions {
                        history_limit: (switch == Switch::HistoryLimit).then_some(0),
                        ..AugmentedLagrangianOptions::default().common
                    },
                    ..Default::default()
                };
                augmented_lagrangian(
                    &mut objective,
                    array![0.0].view(),
                    &bounds,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            }
        }
    };
    Ok((result, seen))
}

/// The retention switches drop their evidence and keep the point, objective, status, counts, and every observed record.
#[test]
fn retention_switches_keep_the_constrained_run() -> Result<()> {
    for method in [
        Method::Slp,
        Method::Sqp,
        Method::Mma,
        Method::AugmentedLagrangian,
        Method::Penalty,
    ] {
        let (reference, reference_seen) = run(method, Switch::Reference)?;
        assert!(reference.n_iterations > 0, "{method:?}: {reference:#?}");
        assert_eq!(
            reference.history.len(),
            reference.n_iterations,
            "{method:?}"
        );
        let sequential = matches!(method, Method::Slp | Method::Sqp | Method::Mma);
        for (k, record) in reference_seen.iter().enumerate() {
            let start = if k == 0 {
                if method == Method::Mma {
                    array![0.2, 0.2]
                } else {
                    array![0.0, 0.0]
                }
            } else {
                reference_seen[k - 1].point.clone()
            };
            if sequential {
                let linearization = record.linearization.as_ref().expect("default derivatives");
                assert_eq!(linearization.point, start, "{method:?} record {k}");
                if method == Method::Slp {
                    let program = record.program_result.as_ref().expect("elastic LP");
                    assert!(
                        program.history.iter().all(|r| r.tableau.is_some()),
                        "{method:?}"
                    );
                }
            } else {
                assert!(record.linearization.is_none(), "{method:?}");
                assert!(record.inner_result.is_some(), "{method:?}");
            }
            if method == Method::Sqp {
                let diagnostics = record.sqp.as_ref().expect("SQP diagnostics");
                assert!(diagnostics.curvature_matrix.is_some(), "{method:?}");
            }
            if method == Method::Mma {
                let diagnostics = record.moving_asymptotes.as_ref().expect("MMA diagnostics");
                assert!(diagnostics.positive_coefficients.is_some(), "{method:?}");
                assert!(diagnostics.negative_coefficients.is_some(), "{method:?}");
            }
        }
        // Each method holds the retention switch of its own evidence.
        let switches = if sequential {
            [Switch::RetainDerivatives, Switch::HistoryLimit]
        } else {
            [Switch::RetainInnerResults, Switch::HistoryLimit]
        };
        for switch in switches {
            let (result, seen) = run(method, switch)?;
            let case = format!("{method:?} {switch:?}");
            assert_eq!(result.point, reference.point, "{case}");
            assert_eq!(result.objective_value, reference.objective_value, "{case}");
            assert_eq!(result.status, reference.status, "{case}");
            assert_eq!(result.n_iterations, reference.n_iterations, "{case}");
            assert_eq!(result.counts, reference.counts, "{case}");
            assert_eq!(seen.len(), reference_seen.len(), "{case}");
            for (record, expected) in seen.iter().zip(&reference_seen) {
                assert_eq!(record.iteration, expected.iteration, "{case}");
                assert_eq!(record.point, expected.point, "{case}");
                assert_eq!(record.objective_value, expected.objective_value, "{case}");
                match switch {
                    Switch::RetainDerivatives => {
                        assert!(record.linearization.is_none(), "{case}");
                        if method == Method::Slp {
                            let program = record.program_result.as_ref().expect("elastic LP");
                            assert!(
                                program.history.iter().all(|r| r.tableau.is_none()),
                                "{case}"
                            );
                        }
                        if let Some(diagnostics) = &record.sqp {
                            assert!(diagnostics.curvature_matrix.is_none(), "{case}");
                        }
                        if let Some(diagnostics) = &record.moving_asymptotes {
                            assert!(diagnostics.positive_coefficients.is_none(), "{case}");
                            assert!(diagnostics.negative_coefficients.is_none(), "{case}");
                        }
                    }
                    Switch::RetainInnerResults => {
                        assert!(record.inner_result.is_none(), "{case}")
                    }
                    Switch::Reference | Switch::HistoryLimit => {}
                }
            }
            if switch == Switch::HistoryLimit {
                assert!(result.history.is_empty(), "{case}");
            } else {
                assert_eq!(result.history.len(), reference.history.len(), "{case}");
            }
        }
    }
    Ok(())
}
