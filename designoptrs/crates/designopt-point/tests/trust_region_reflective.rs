//! Protect strict interior steps, scaled stationarity and reflective trial evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::least_squares::{LeastSquaresLoss, LeastSquaresOptions};
use designopt_point::trust_region_reflective::*;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn row(data: &Value) -> Array1<f64> {
    Array1::from_iter(
        data.as_array()
            .unwrap()
            .iter()
            .map(|x| match x["value"].as_str() {
                Some("negative_infinity") => f64::NEG_INFINITY,
                Some("positive_infinity") => f64::INFINITY,
                _ => x.as_f64().unwrap(),
            }),
    )
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-14 + 1e-12 * expected.abs(),
        "{actual} differs from {expected}"
    );
}

/// Pin reflection, robust fixed-coordinate scaling and the overflowing unshifted step.
#[test]
fn reflective_trials_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G092-trust-region-reflective.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let start = row(&case["initial_design"]);
        let bounds = PointBounds::new(row(&case["lower"]), row(&case["upper"]))?;
        let target = row(&case["target"]);
        let matrix = Array2::from_shape_fn((target.len(), start.len()), |(i, j)| {
            case["jacobian"][i][j].as_f64().unwrap()
        });
        let mut residual = |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) - &target);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(matrix.clone());
        let options = TrustRegionReflectiveOptions {
            common: LeastSquaresOptions {
                loss: LeastSquaresLoss::from_name(case["loss"].as_str().unwrap()).unwrap(),
                max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
                ..Default::default()
            },
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            subproblem: ReflectiveSubproblem::from_name(case["subproblem"].as_str().unwrap())
                .unwrap(),
            ..Default::default()
        };
        let outcome = trust_region_reflective(
            &mut residual,
            start.view(),
            Some(&bounds),
            &options,
            Some(&mut jacobian),
            None,
        );
        if let Some(message) = case["error"].as_str() {
            assert!(outcome.unwrap_err().to_string().contains(message));
            continue;
        }
        let fit = outcome?;
        assert_eq!(fit.status.as_str(), case["status"]);
        assert_eq!(fit.success, case["success"]);
        assert_eq!(fit.n_iterations, case["n_iterations"]);
        assert_eq!(fit.counts.objective, case["counts"]["objective"]);
        assert_eq!(
            fit.counts.objective_batches,
            case["counts"]["objective_batches"]
        );
        assert_eq!(fit.counts.gradient, case["counts"]["gradient"]);
        assert_eq!(fit.counts.subproblems, case["counts"]["subproblems"]);
        assert_eq!(case["gradient_norm"]["state"], "unavailable");
        assert!(fit.gradient_norm.is_none());
        for (actual, expected) in [
            (&fit.initial_point, row(&case["initial_point"])),
            (&fit.point, row(&case["point"])),
        ] {
            assert_eq!(actual.len(), expected.len());
            for (&a, &b) in actual.iter().zip(&expected) {
                close(a, b);
            }
        }
        if case["objective_value"]["value"] == "nan" {
            assert!(fit.objective_value.is_none() && fit.final_residuals.is_none());
        } else {
            close(
                fit.objective_value.unwrap(),
                case["objective_value"].as_f64().unwrap(),
            );
        }
        let history = case["history"].as_array().unwrap();
        assert_eq!(fit.history.len(), history.len());
        for (trial, expected) in fit.history.iter().zip(history) {
            assert_eq!(trial.step_kind.as_str(), expected["step_kind"]);
            assert_eq!(trial.step_accepted, expected["step_accepted"]);
            for (key, value) in [
                ("gradient_norm", trial.gradient_norm),
                ("predicted_reduction", trial.predicted_reduction),
                ("actual_reduction", trial.actual_reduction),
                ("agreement_ratio", trial.agreement_ratio),
                ("bound_penalty", trial.bound_penalty),
                ("next_trust_radius", trial.next_trust_radius),
            ] {
                close(value, expected[key].as_f64().unwrap());
            }
        }
    }
    Ok(())
}

/// Both solves recover the Beale and extended Rosenbrock minima with interior probes.
#[test]
fn reference_fits_keep_every_evaluation_inside_the_box() -> Result<()> {
    for number in [5, 21] {
        let case = more_garbow_hillstrom(number)?;
        let bounds = PointBounds::new(
            Array1::from_elem(case.design.len(), -1.2),
            Array1::from_elem(case.design.len(), 4.0),
        )?;
        for subproblem in ReflectiveSubproblem::ALL {
            let mut rows = 0;
            let mut residual = |x: ArrayView1<'_, f64>| {
                assert!(x.iter().all(|&xi| -1.2 < xi && xi < 4.0));
                rows += 1;
                case.problem.residual(x)
            };
            let options = TrustRegionReflectiveOptions {
                subproblem,
                common: LeastSquaresOptions {
                    evaluation_batch_size: None,
                    ..Default::default()
                },
                ..Default::default()
            };
            let fit = trust_region_reflective(
                &mut residual,
                case.problem.initial_design.view(),
                Some(&bounds),
                &options,
                None,
                None,
            )?;
            assert_eq!(
                fit.status,
                OptimizationStatus::Converged,
                "{number} {subproblem:?} {}",
                fit.message
            );
            assert!(
                fit.point
                    .iter()
                    .zip(&case.design)
                    .all(|(&a, &b)| (a - b).abs() < 1e-5)
            );
            assert!((fit.objective_value.unwrap() - case.value).abs() < 1e-10);
            assert_eq!(fit.counts.objective, rows);
            assert_eq!(fit.counts.subproblems, fit.n_iterations);
        }
    }
    Ok(())
}

/// A small singular value may carry all descent, even on a trust boundary.
#[test]
fn full_solve_keeps_small_singular_directions() -> Result<()> {
    for (diagonal, target, expected, radius) in [
        (array![1e16, 1.], array![0., 2.], array![0., 1.], 1.0),
        (
            array![1., 2., 3.],
            array![2., 2.5, 10. / 3.],
            array![1., 1., 1.],
            3.0_f64.sqrt(),
        ),
        (array![1., 1e-309], array![1., 1.], array![1., 0.], 1.0),
    ] {
        let mut residual = |x: ArrayView1<'_, f64>| Ok(&diagonal * &x - &target);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(Array2::from_diag(&diagonal));
        let mut options = TrustRegionReflectiveOptions {
            initial_radius: radius,
            ..Default::default()
        };
        options.common.max_iterations = 1;
        let fit = trust_region_reflective(
            &mut residual,
            Array1::zeros(target.len()).view(),
            None,
            &options,
            Some(&mut jacobian),
            None,
        )?;
        assert_eq!(fit.status, OptimizationStatus::MaxIterations);
        for (&a, &b) in fit.point.iter().zip(&expected) {
            close(a, b);
        }
        assert!(fit.gradient_norm.is_none());
    }
    Ok(())
}

/// Row rotations and coupled columns must not erase the only descent direction.
#[test]
fn dense_jacobians_keep_small_descent_directions() -> Result<()> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    // A power of two preserves exact cancellation in the coupled residual.
    let large = 2.0_f64.powi(664);
    for (matrix, target, step, cost, final_cost) in [
        (
            array![[1e200, 1.], [1e200, -1.]],
            array![2., -2.],
            array![0., 1.],
            1.0,
            0.0,
        ),
        (
            array![[large, 1.], [0., 1.]],
            array![0., 2.],
            array![-1.0 / large, 1.],
            0.5,
            0.0,
        ),
        (
            array![[s * 1e16, s], [s * 1e16, -s]],
            array![2. * s, -2. * s],
            array![0., 1.],
            0.5,
            0.0,
        ),
        (
            array![[s, s * 1e-309], [s, -s * 1e-309]],
            array![1.5 * s, -0.5 * s],
            array![0.5, 0.75_f64.sqrt()],
            0.5,
            0.5,
        ),
        (
            array![[0.6, 0.8 * 1e-309], [0.8, -0.6 * 1e-309]],
            array![1.1, -0.2],
            array![0.5, 0.75_f64.sqrt()],
            0.5,
            0.5,
        ),
    ] {
        let mut residual = |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) - &target);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(matrix.clone());
        let fit = trust_region_reflective(
            &mut residual,
            array![0., 0.].view(),
            None,
            &Default::default(),
            Some(&mut jacobian),
            None,
        )?;
        assert_eq!(
            fit.status,
            OptimizationStatus::Converged,
            "{matrix} {}",
            fit.message
        );
        let first = &fit.history[0];
        assert!(first.step_accepted && first.actual_reduction > 0.0);
        for (&a, &b) in first.trial_point.iter().zip(&step) {
            close(a, b);
        }
        close(first.trial_objective, cost);
        close(fit.objective_value.unwrap(), final_cost);
    }
    Ok(())
}

/// A lost rotation cannot turn genuinely correlated columns into an orthogonal model.
#[test]
fn subnormal_spacing_does_not_hide_large_correlations() -> Result<()> {
    let t = f64::from_bits(1);
    // The column cosine is 1/sqrt(5), yet the required tangent is about t/4.
    let matrix = array![[4.0, t], [0.0, 2.0 * t]];
    let mut residual = |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) - array![1.0, 1.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(matrix.clone());
    let fit = trust_region_reflective(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &Default::default(),
        Some(&mut jacobian),
        None,
    )?;
    assert_eq!(fit.status, OptimizationStatus::NumericalError);
    assert_eq!(fit.n_iterations, 0);
    assert_eq!(fit.gradient_norm, Some(4.0));
    Ok(())
}

/// A fixed coordinate contributes to the cost, but cannot block scaled stationarity.
#[test]
fn fixed_coordinate_stays_out_of_the_scaled_gradient() -> Result<()> {
    let bounds = PointBounds::new(array![2.0, 0.0], array![2.0, 1.0])?;
    let mut residual = |x: ArrayView1<'_, f64>| Ok(&x - &array![12.0, 3.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(Array2::eye(2));
    let mut options = TrustRegionReflectiveOptions::default();
    options.common.loss = LeastSquaresLoss::Huber;
    options.common.history_stride = 2;
    options.common.history_limit = Some(2);
    let fit = trust_region_reflective(
        &mut residual,
        bounds.lower().view(),
        Some(&bounds),
        &options,
        Some(&mut jacobian),
        None,
    )?;
    assert!(fit.success && fit.point[1] < 1.0);
    assert_eq!(fit.point[0], 2.0);
    assert_eq!(fit.outlier_count, Some(2));
    close(fit.gradient_norm.unwrap(), 1.0 - fit.point[1]);
    assert!((fit.objective_value.unwrap() - 11.0).abs() < 1e-8);
    assert_eq!(fit.history.len(), 2);
    assert_eq!(fit.history.last().unwrap().iteration, fit.n_iterations);
    for record in fit.history {
        assert_eq!(record.gradient.unwrap()[0], 0.0);
    }
    Ok(())
}

/// An isolated interior float requires analytic derivative evidence.
#[test]
fn one_interior_value_requires_an_analytic_jacobian() -> Result<()> {
    let bounds = PointBounds::new(array![1.0_f64.next_down()], array![1.0_f64.next_up()])?;
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.0]]);
    let fit = trust_region_reflective(
        &mut residual,
        bounds.lower().view(),
        Some(&bounds),
        &Default::default(),
        None,
        None,
    )?;
    assert_eq!(fit.status, OptimizationStatus::NumericalError);
    assert_eq!(fit.counts.gradient, 0);
    let analytic = trust_region_reflective(
        &mut residual,
        bounds.lower().view(),
        Some(&bounds),
        &Default::default(),
        Some(&mut jacobian),
        None,
    )?;
    assert!(analytic.success);
    assert_eq!(analytic.point, array![1.0]);
    Ok(())
}

/// A denied endpoint verification cannot reuse the previous scaled gradient.
#[test]
fn denied_stationarity_check_clears_previous_evidence() -> Result<()> {
    let mut options = TrustRegionReflectiveOptions::default();
    options.common.step_tolerance = 2.0;
    options.common.max_iterations = 1;
    options.common.max_evaluations = Some(4);
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0]);
    let fit =
        trust_region_reflective(&mut residual, array![0.].view(), None, &options, None, None)?;
    assert_eq!(fit.status, OptimizationStatus::MaxEvaluations);
    assert!(fit.gradient_norm.is_none() && !fit.success);
    assert_eq!(fit.counts.objective, 4);
    assert_eq!(fit.counts.gradient, 2);
    assert_eq!(fit.counts.subproblems, 1);
    Ok(())
}

/// Unrepresentable distance to a finite bound cannot produce stationarity evidence.
#[test]
fn overflowed_distance_does_not_certify_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![f64::NEG_INFINITY], array![1e308])?;
    let mut residual = |_: ArrayView1<'_, f64>| Ok(array![-1.]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.]]);
    let fit = trust_region_reflective(
        &mut residual,
        array![-1e308].view(),
        Some(&bounds),
        &Default::default(),
        Some(&mut jacobian),
        None,
    )?;
    assert_eq!(fit.status, OptimizationStatus::NumericalError);
    assert!(fit.gradient_norm.is_none() && !fit.success);
    Ok(())
}

/// The stop callback sees rejected trials even without history or retained derivatives.
#[test]
fn callback_precedes_stagnation_and_observes_retries() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0].exp() - 10.]);
    let mut options = TrustRegionReflectiveOptions {
        initial_radius: 10.0,
        ..Default::default()
    };
    options.common.retain_history = false;
    options.common.retain_derivatives = false;
    options.common.retain_derivative_records = true;
    options.common.step_tolerance = 3.0;
    let mut progress = |trial: &TrustRegionReflectiveIteration| {
        assert!(
            trial.jacobian.is_none()
                && trial.search_direction.is_none()
                && trial.gradient.is_none()
        );
        assert_eq!(trial.jacobian_record.is_some(), trial.iteration == 1);
        trial.iteration == 2
    };
    let fit = trust_region_reflective(
        &mut residual,
        array![0.].view(),
        None,
        &options,
        None,
        Some(&mut progress),
    )?;
    assert_eq!(fit.status, OptimizationStatus::Stopped);
    assert!(fit.history.is_empty());
    assert_eq!(fit.counts.gradient, 1);
    assert_eq!(fit.n_iterations, 2);
    Ok(())
}

/// Invalid trust-region controls identify the offending field.
#[test]
fn invalid_radius_and_threshold_name_the_field() {
    for (options, name) in [
        (
            TrustRegionReflectiveOptions {
                maximum_radius: 0.5,
                ..Default::default()
            },
            "maximum_radius",
        ),
        (
            TrustRegionReflectiveOptions {
                acceptance_threshold: 0.25,
                ..Default::default()
            },
            "acceptance_threshold",
        ),
        (
            TrustRegionReflectiveOptions {
                acceptance_threshold: f64::NAN,
                ..Default::default()
            },
            "acceptance_threshold",
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(name));
    }
}
