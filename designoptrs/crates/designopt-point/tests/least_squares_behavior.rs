//! Qualify residual solvers against analytic stationary points, nonlinear models, and hard budgets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::least_squares::{
    GaussNewtonOptions, LeastSquaresOptions, LevenbergMarquardtOptions, gauss_newton,
    levenberg_marquardt,
};
use ndarray::{Array1, ArrayView1, array};

/// Reject acceptance thresholds outside the adaptive damping contract before any residual callback runs.
#[test]
fn damping_acceptance_threshold_preserves_the_rejected_trial_update_regime() {
    let mut calls = 0;
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls += 1;
        Ok(array![x[0] - 1.0])
    };
    for threshold in [0.25, 0.5, 1.0, -0.01, f64::NAN] {
        let options = LevenbergMarquardtOptions {
            acceptance_threshold: threshold,
            ..Default::default()
        };
        assert!(
            levenberg_marquardt(
                &mut residual,
                array![0.0].view(),
                None,
                &options,
                None,
                None
            )
            .is_err()
        );
    }
    assert_eq!(calls, 0);
    assert!(
        LevenbergMarquardtOptions {
            acceptance_threshold: 0.0,
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
    assert!(
        LevenbergMarquardtOptions {
            acceptance_threshold: 0.249,
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
}

/// Records without the Jacobian keep the solver path, the counts, and the status.
///
/// This protects the `retain_derivatives` switch against a change of the numerical result and
/// against records that still copy the residual Jacobian.
#[test]
fn records_without_jacobians_keep_the_levenberg_marquardt_result() {
    let solve = |retain_derivatives: bool| {
        let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            Ok(array![x[0] * x[0] - 2.0, x[0] * x[1] - 1.0, x[1] - 0.5])
        };
        let options = LevenbergMarquardtOptions {
            common: LeastSquaresOptions {
                retain_derivatives,
                ..LeastSquaresOptions::default()
            },
            ..LevenbergMarquardtOptions::default()
        };
        levenberg_marquardt(
            &mut residual,
            array![1.0, 1.0].view(),
            None,
            &options,
            None,
            None,
        )
        .unwrap()
    };
    let full = solve(true);
    let lean = solve(false);
    assert_eq!(lean.status, full.status);
    assert_eq!(lean.point, full.point);
    assert_eq!(lean.counts, full.counts);
    assert!(!full.history.is_empty());
    assert!(full.history.iter().all(|record| record.jacobian.is_some()));
    assert!(lean.history.iter().all(|record| record.jacobian.is_none()));
}

/// Verify linear stationarity on a permitted pass after the accepted Gauss-Newton step.
#[test]
fn linear_residuals_converge_on_a_permitted_verification_pass() {
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0] - 1.0, 2.0 * (x[0] - 1.0), x[1] + 2.0])
    };
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]);
    let options = GaussNewtonOptions {
        common: LeastSquaresOptions {
            max_iterations: 2,
            ..LeastSquaresOptions::default()
        },
        ..GaussNewtonOptions::default()
    };
    let result = gauss_newton(
        &mut residual,
        array![3.0, 4.0].view(),
        None,
        &options,
        Some(&mut jacobian),
        None,
    )
    .unwrap();
    assert!(
        result.success,
        "{}: {:?}",
        result.message, result.gradient_norm
    );
    assert_eq!(result.n_iterations, 1);
    assert!(
        (&result.point - array![1.0, -2.0])
            .iter()
            .all(|v| v.abs() < 1e-10)
    );
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.counts.gradient, 2);
}

/// Allow dependent Jacobian columns and a nonzero stationary residual vector.
#[test]
fn rank_deficient_residuals_retain_minimum_norm_and_stationarity_evidence() {
    let mut residual =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0] + x[1] - 1.0, 2.0]) };
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.0, 1.0], [0.0, 0.0]]);
    let result = gauss_newton(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &GaussNewtonOptions::default(),
        Some(&mut jacobian),
        None,
    )
    .unwrap();
    assert!(result.success, "{}", result.message);
    assert_eq!(result.history[0].jacobian_rank, 1);
    assert!(
        (&result.point - array![0.5, 0.5])
            .iter()
            .all(|v| v.abs() < 1e-10)
    );
    assert!((result.objective_value.unwrap() - 2.0).abs() < 1e-10);
    assert!(result.final_residuals.unwrap()[1] > 1.9);
}

/// Protect the rank rule `max(rows, columns) * EPSILON`: a singular value of 1e-13 counts as nonzero.
#[test]
fn default_rank_cutoff_keeps_small_but_resolvable_singular_values() {
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0] - 1.0, 1e-13 * x[1] - 1e-13])
    };
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.0, 0.0], [0.0, 1e-13]]);
    let mut options = GaussNewtonOptions::default();
    options.common.max_iterations = 1;
    let result = gauss_newton(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &options,
        Some(&mut jacobian),
        None,
    )
    .unwrap();
    assert_eq!(result.history[0].jacobian_rank, 2);
    options.common.rank_tolerance = Some(1e-12);
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0] - 1.0, 1e-13 * x[1] - 1e-13])
    };
    let result = gauss_newton(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &options,
        Some(&mut jacobian),
        None,
    )
    .unwrap();
    assert_eq!(result.history[0].jacobian_rank, 1);
}

/// Verify central Jacobians and adaptive damping on a nonlinear scalar residual.
#[test]
fn nonlinear_residuals_converge_with_native_damping_and_numerical_jacobians() {
    let mut residual =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0] * x[0] - 2.0]) };
    let options = LevenbergMarquardtOptions {
        common: LeastSquaresOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-9,
            ..LeastSquaresOptions::default()
        },
        ..LevenbergMarquardtOptions::default()
    };
    let result = levenberg_marquardt(
        &mut residual,
        array![0.1].view(),
        None,
        &options,
        None,
        None,
    )
    .unwrap();
    assert!(
        result.success,
        "{}: x={:?}, g={:?}",
        result.message, result.point, result.gradient_norm
    );
    assert!((result.point[0] - 2.0_f64.sqrt()).abs() < 1e-8);
    assert!(result.counts.objective > result.counts.gradient);
    assert!(result.history.iter().any(|record| !record.step_accepted));
    assert!(result.history.iter().all(|record| record.damping.is_some()));
}

/// Deny an explicit Jacobian batch before any probe when the remaining budget cannot fit it.
#[test]
fn residual_budgets_do_not_invent_stationarity() {
    let mut calls = 0;
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls += 1;
        Ok(array![x[0] - 1.0])
    };
    let options = GaussNewtonOptions {
        common: LeastSquaresOptions {
            max_evaluations: Some(2),
            ..LeastSquaresOptions::default()
        },
        ..GaussNewtonOptions::default()
    };
    let result = gauss_newton(
        &mut residual,
        array![0.0].view(),
        None,
        &options,
        None,
        None,
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 1);
    assert_eq!(result.gradient_norm, None);
    let no_calls = GaussNewtonOptions {
        common: LeastSquaresOptions {
            max_evaluations: Some(0),
            ..LeastSquaresOptions::default()
        },
        ..GaussNewtonOptions::default()
    };
    let result = gauss_newton(
        &mut residual,
        array![0.0].view(),
        None,
        &no_calls,
        None,
        None,
    )
    .unwrap();
    assert_eq!(result.counts.objective, 0);
    assert!(result.objective_value.is_none());
    assert!(result.final_residuals.is_none());
    assert_eq!(calls, 1);
}

/// A large displacement threshold must report nonstationary stagnation, even after actual improvement.
#[test]
fn small_step_rule_cannot_report_false_success() {
    let mut residual =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0] * x[0] - 2.0]) };
    let mut jacobian = |x: ArrayView1<'_, f64>| Ok(array![[2.0 * x[0]]]);
    let options = GaussNewtonOptions {
        common: LeastSquaresOptions {
            step_tolerance: 100.0,
            gradient_tolerance: 1e-14,
            ..LeastSquaresOptions::default()
        },
        ..GaussNewtonOptions::default()
    };
    let result = gauss_newton(
        &mut residual,
        array![2.0].view(),
        None,
        &options,
        Some(&mut jacobian),
        None,
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert!(!result.success);
    assert!(result.gradient_norm.unwrap() > 1e-14);
    assert!(result.objective_value.unwrap() < result.initial_objective_value.unwrap());
}

/// Keep observation independent of history storage and reject changing residual dimensions.
#[test]
fn observation_and_callback_validation_keep_their_contracts() {
    let mut residual =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0] * x[0] - 2.0]) };
    let mut jacobian = |x: ArrayView1<'_, f64>| Ok(array![[2.0 * x[0]]]);
    let mut observed = 0;
    let mut progress = |_: &designopt_point::least_squares::LeastSquaresIteration| {
        observed += 1;
        true
    };
    let options = GaussNewtonOptions {
        common: LeastSquaresOptions {
            retain_history: false,
            ..LeastSquaresOptions::default()
        },
        ..GaussNewtonOptions::default()
    };
    let result = gauss_newton(
        &mut residual,
        array![2.0].view(),
        None,
        &options,
        Some(&mut jacobian),
        Some(&mut progress),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(observed, 1);
    assert!(result.history.is_empty());
    let mut count = 0;
    let mut changing = |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        count += 1;
        Ok(Array1::zeros(count))
    };
    assert!(
        gauss_newton(
            &mut changing,
            array![0.0].view(),
            None,
            &GaussNewtonOptions::default(),
            None,
            None
        )
        .is_err()
    );
}

/// Protect against a closed-form damped step that leaves the augmented-model solution.
/// One Jacobian decomposition must serve rejected trials and still reach the same stationary point.
#[test]
fn closed_form_damped_steps_reach_the_augmented_solution() {
    let mut points = Vec::new();
    for closed_form in [false, true] {
        let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            Ok(array![
                10.0 * (x[1] - x[0] * x[0]),
                1.0 - x[0],
                0.5 * (x[0] + x[1] - 2.0)
            ])
        };
        let options = LevenbergMarquardtOptions {
            common: LeastSquaresOptions {
                gradient_tolerance: 1e-10,
                ..LeastSquaresOptions::default()
            },
            initial_damping: 10.0,
            closed_form_damped_steps: closed_form,
            ..LevenbergMarquardtOptions::default()
        };
        let result = levenberg_marquardt(
            &mut residual,
            array![-1.2, 1.0].view(),
            None,
            &options,
            None,
            None,
        )
        .unwrap();
        assert!(result.success, "{closed_form}: {}", result.message);
        assert!(result.history.iter().any(|record| !record.step_accepted));
        points.push(result.point);
    }
    for (default, closed) in points[0].iter().zip(&points[1]) {
        assert!((default - closed).abs() < 1e-7, "{points:?}");
    }
}

/// Run Levenberg-Marquardt on the residuals `[x0 - 1, 2 (x1 + 1)]` from `[0, 0]` without bounds.
fn damping_fixture_run(
    common: LeastSquaresOptions,
    progress: Option<&mut designopt_point::least_squares::LeastSquaresProgressCallback<'_>>,
) -> Result<designopt_point::least_squares::LeastSquaresResult> {
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0] - 1.0, 2.0 * (x[1] + 1.0)])
    };
    levenberg_marquardt(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &LevenbergMarquardtOptions {
            common,
            ..Default::default()
        },
        None,
        progress,
    )
}

/// Levenberg-Marquardt reports the damping of its next trial in every termination.
///
/// Fixture: residuals `[x0 - 1, 2 (x1 + 1)]` from `[0, 0]` without bounds. A converged run reports the
/// `next_damping` of its last record, with and without retained history, and the same value with a
/// one-record history cap. Zero iterations and a zero residual budget report `initial_damping`. A
/// progress callback that stops after the first trial reports that trial's `next_damping`, with and
/// without retained history. Gauss-Newton reports `None`. Damping values compare exactly.
///
/// Regression: the damping exists only in records, a stop reports the damping of the stopped trial, or
/// an early return loses the initial damping.
#[test]
fn levenberg_marquardt_reports_the_damping_of_the_next_trial() -> Result<()> {
    let initial = LevenbergMarquardtOptions::default().initial_damping;
    let retained = damping_fixture_run(LeastSquaresOptions::default(), None)?;
    let last = retained.history.last().expect("retained record");
    assert!(retained.final_damping.is_some());
    assert_eq!(retained.final_damping, last.next_damping);
    let unretained = damping_fixture_run(
        LeastSquaresOptions {
            retain_history: false,
            ..Default::default()
        },
        None,
    )?;
    assert!(unretained.history.is_empty());
    assert_eq!(unretained.final_damping, retained.final_damping);
    let capped = damping_fixture_run(
        LeastSquaresOptions {
            history_limit: Some(1),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(capped.final_damping, retained.final_damping);
    for common in [
        LeastSquaresOptions {
            max_iterations: 0,
            ..Default::default()
        },
        LeastSquaresOptions {
            max_evaluations: Some(0),
            ..Default::default()
        },
    ] {
        assert_eq!(
            damping_fixture_run(common, None)?.final_damping,
            Some(initial)
        );
    }
    for retain_history in [true, false] {
        let mut observed = None;
        let mut first_trial = |record: &designopt_point::least_squares::LeastSquaresIteration| {
            observed = record.next_damping;
            true
        };
        let stopped = damping_fixture_run(
            LeastSquaresOptions {
                retain_history,
                ..Default::default()
            },
            Some(&mut first_trial),
        )?;
        assert_eq!(stopped.status, OptimizationStatus::Stopped);
        assert!(
            observed.is_some() && observed != Some(initial),
            "{observed:?}"
        );
        assert_eq!(stopped.final_damping, observed);
    }
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0] - 1.0, 2.0 * (x[1] + 1.0)])
    };
    let gauss = gauss_newton(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &GaussNewtonOptions::default(),
        None,
        None,
    )?;
    assert_eq!(gauss.final_damping, None);
    Ok(())
}
