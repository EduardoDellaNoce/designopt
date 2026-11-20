//! Protect the diagnostic retention switches of the constrained solvers: they drop evidence, never change the run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerSolver, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals, ConstraintTolerances,
    MovingAsymptotesOptions, NonlinearConstraints, PenaltyOptions, SequentialOptions,
    augmented_lagrangian, method_of_moving_asymptotes, penalty_barrier,
    sequential_linear_programming, sequential_quadratic_programming,
};
use designopt_point::gradient_methods::LocalOptions;
use ndarray::{ArrayView1, array};

/// Edit the common options of one run to select one retention switch.
type OptionsChange = fn(&mut ConstrainedOptions);

/// Name one constrained method of the fixtures.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    Slp,
    Sqp,
    Mma,
    AugmentedLagrangian,
    Penalty,
}

/// Run one method on its fixture after `change` edits the common options.
///
/// SLP and SQP minimize `(x1 - 1)^2 + (x2 - 1)^2` with `x1 + x2 - 1 <= 0` on `[-2, 2]^2` from `[0, 0]`; MMA solves the
/// same model on `[0, 2]^2` from `[0.2, 0.2]`. The augmented Lagrangian and penalty minimize `(x - 2)^2` with
/// `x - 1 = 0` on `[-3, 3]` from `[0]`, both with a quasi-Newton inner solver. Output is the result and a copy of
/// every record that the progress callback observed.
fn run(
    method: Method,
    change: impl Fn(&mut ConstrainedOptions),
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
                let mut options = MovingAsymptotesOptions::default();
                change(&mut options.common);
                method_of_moving_asymptotes(
                    &mut objective,
                    array![0.2, 0.2].view(),
                    &PointBounds::new(array![0.0, 0.0], array![2.0, 2.0])?,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            } else {
                let mut options = SequentialOptions::default();
                change(&mut options.common);
                let solve = if method == Method::Slp {
                    sequential_linear_programming
                } else {
                    sequential_quadratic_programming
                };
                solve(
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
            let inner = Some(ConstrainedInnerSolver::QuasiNewton(LocalOptions::default()));
            if method == Method::Penalty {
                let mut options = PenaltyOptions::default();
                options.common.inner_solver = inner;
                change(&mut options.common);
                penalty_barrier(
                    &mut objective,
                    array![0.0].view(),
                    &bounds,
                    &mut constraints,
                    &options,
                    Some(&mut observe),
                )?
            } else {
                let mut options = AugmentedLagrangianOptions::default();
                options.common.inner_solver = inner;
                change(&mut options.common);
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
///
/// Each method runs once with default options and once with each switch: `retain_derivatives: false`,
/// `retain_inner_results: false`, and `history_limit: Some(0)`. Both runs give equal `point`, `objective_value`,
/// `status`, `n_iterations`, and `counts`, and the progress callback observes the same records (iteration, point,
/// objective). Under its switch, `linearization`, `SqpDiagnostics::curvature_matrix`, the MMA coefficients, and
/// `inner_result` are `None`, the SLP elastic LP records keep no tableau, and `Some(0)` leaves the history empty.
/// In the default run, each SLP, SQP, and MMA linearization belongs to the design before its iteration: the previous
/// record's point, or the start.
///
/// Regression: a retention switch changes the run, a disabled history hides records from progress callbacks, or a
/// switch keeps the evidence that it should drop.
#[test]
fn retention_switches_keep_the_constrained_run() -> Result<()> {
    let switches: [(&str, OptionsChange); 3] = [
        ("retain_derivatives", |options| {
            options.retain_derivatives = false
        }),
        ("retain_inner_results", |options| {
            options.retain_inner_results = false
        }),
        ("history_limit", |options| options.history_limit = Some(0)),
    ];
    for method in [
        Method::Slp,
        Method::Sqp,
        Method::Mma,
        Method::AugmentedLagrangian,
        Method::Penalty,
    ] {
        let (reference, reference_seen) = run(method, |_| {})?;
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
        for (name, switch) in switches {
            let (result, seen) = run(method, switch)?;
            let case = format!("{method:?} {name}");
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
                match name {
                    "retain_derivatives" => {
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
                    "retain_inner_results" => assert!(record.inner_result.is_none(), "{case}"),
                    _ => {}
                }
            }
            if name == "history_limit" {
                assert!(result.history.is_empty(), "{case}");
            } else {
                assert_eq!(result.history.len(), reference.history.len(), "{case}");
            }
        }
    }
    Ok(())
}
