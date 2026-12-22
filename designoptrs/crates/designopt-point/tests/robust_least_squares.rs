//! Verify robust least-squares costs and stationarity at the retained design.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_point::least_squares::{
    GaussNewtonOptions, LeastSquaresLoss, LeastSquaresOptions, LevenbergMarquardtOptions,
    gauss_newton, levenberg_marquardt,
};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

/// Compare one scalar under the rounding allowance stated in the reference file.
fn close(actual: f64, expected: &Value) {
    let expected = expected.as_f64().unwrap();
    assert!(
        (actual - expected).abs() <= 1e-13 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

/// Check the true cost, evidence, raw observations and accepted steps against DesignOptPy.
#[test]
fn weighted_steps_and_budget_stops_match_reference() {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G075-robust-loss.json")).unwrap();
    for case in data["cases"].as_array().unwrap() {
        let common = LeastSquaresOptions {
            loss: LeastSquaresLoss::from_name(case["loss"].as_str().unwrap()).unwrap(),
            loss_scale: case["loss_scale"].as_f64().unwrap(),
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: Some(case["evaluation_budget"]["total"].as_u64().unwrap() as usize),
            ..Default::default()
        };
        let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[0], x[0] - 6.0]);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(Array2::ones((3, 1)));
        let result = match case["method"].as_str().unwrap() {
            "gauss-newton" => gauss_newton(
                &mut residual,
                array![2.0].view(),
                None,
                &GaussNewtonOptions {
                    common,
                    ..Default::default()
                },
                Some(&mut jacobian),
                None,
            ),
            "levenberg-marquardt" => levenberg_marquardt(
                &mut residual,
                array![2.0].view(),
                None,
                &LevenbergMarquardtOptions {
                    common,
                    initial_damping: case["initial_damping"].as_f64().unwrap(),
                    ..Default::default()
                },
                Some(&mut jacobian),
                None,
            ),
            method => panic!("Unknown reference method {method}"),
        };
        if let Some(error) = case["error"].as_str() {
            assert!(
                matches!(result, Err(DesignOptError::InvalidInput(message)) if message == error)
            );
            continue;
        }
        let result = result.unwrap();
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        close(result.point[0], &case["point"][0]);
        for (name, count) in [
            ("inlier_count", result.inlier_count),
            ("outlier_count", result.outlier_count),
        ] {
            if case[name]["state"] == "unavailable" {
                assert_eq!(count, None);
            } else {
                assert_eq!(case[name], count.unwrap());
            }
        }
        for (name, actual) in [
            ("objective_value", result.objective_value),
            ("initial_objective_value", result.initial_objective_value),
            ("gradient_norm", result.gradient_norm),
        ] {
            if case[name].is_number() {
                close(actual.unwrap(), &case[name]);
            } else {
                assert_eq!(actual, None);
            }
        }
        if let Some(accepted) = case["step_accepted"].as_bool() {
            let first = &result.history[0];
            assert_eq!(first.step_accepted, accepted);
            assert_eq!(first.residuals, array![2.0, 2.0, -4.0]);
            assert_eq!(
                first.jacobian.as_ref().unwrap(),
                &Array2::<f64>::ones((3, 1))
            );
            close(first.gradient[0], &case["gradient"][0]);
            close(first.objective_value, &case["objective_value"]);
            close(
                first.trials.last().unwrap().objective_value,
                &case["objective_value"],
            );
            if case["predicted_reduction"].is_number() {
                close(
                    first.predicted_reduction.unwrap(),
                    &case["predicted_reduction"],
                );
                close(first.actual_reduction, &case["actual_reduction"]);
            }
        }
    }
}

/// The two damped solves and Gauss-Newton recover a line despite a shifted observation.
#[test]
fn huber_fit_limits_the_slope_change() {
    let mut residual = |p: ArrayView1<'_, f64>| {
        let mut values =
            ndarray::Array1::from_shape_fn(9, |i| (p[0] - 1.0) * i as f64 + p[1] - 3.0);
        values[8] -= 12.0;
        Ok(values)
    };
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(Array2::from_shape_fn((9, 2), |(i, j)| {
            if j == 0 { i as f64 } else { 1.0 }
        }))
    };
    for damped in [None, Some(false), Some(true)] {
        let common = LeastSquaresOptions {
            loss: LeastSquaresLoss::Huber,
            retain_history: false,
            ..Default::default()
        };
        let start = array![0.0, 0.0];
        let fit = if let Some(closed_form_damped_steps) = damped {
            levenberg_marquardt(
                &mut residual,
                start.view(),
                None,
                &LevenbergMarquardtOptions {
                    common,
                    closed_form_damped_steps,
                    ..Default::default()
                },
                Some(&mut jacobian),
                None,
            )
        } else {
            gauss_newton(
                &mut residual,
                start.view(),
                None,
                &GaussNewtonOptions {
                    common,
                    ..Default::default()
                },
                Some(&mut jacobian),
                None,
            )
        }
        .unwrap();
        assert!(fit.success, "{}", fit.message);
        // The shifted observation contributes -1 to the intercept gradient and -8 to the slope.
        assert!((fit.point[0] - 31.0 / 28.0).abs() < 1e-7);
        assert!((fit.point[1] - 2.75).abs() < 1e-7);
        assert_eq!((fit.inlier_count, fit.outlier_count), (Some(8), Some(1)));
        let residuals = fit.final_residuals.unwrap();
        let clipped = residuals.mapv(|r| r.clamp(-1.0, 1.0));
        let gradient = jacobian(fit.point.view()).unwrap().t().dot(&clipped);
        let norm = gradient[0].abs().max(gradient[1].abs());
        assert!((fit.gradient_norm.unwrap() - norm).abs() < 1e-12);
    }
}

/// The parser accepts shared spellings and validates scales even for ordinary least squares.
#[test]
fn loss_choices_and_scale_domain() {
    assert_eq!(
        LeastSquaresLoss::from_name("SOFT_L1"),
        Some(LeastSquaresLoss::SoftL1)
    );
    assert_eq!(LeastSquaresLoss::from_name("invalid"), None);
    for loss in LeastSquaresLoss::ALL {
        assert_eq!(serde_json::to_value(loss).unwrap(), loss.as_str());
    }
    for loss_scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = LeastSquaresOptions {
            loss_scale,
            ..Default::default()
        };
        assert!(
            options
                .validate()
                .unwrap_err()
                .to_string()
                .contains("loss_scale")
        );
    }
}
