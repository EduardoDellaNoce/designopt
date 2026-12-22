//! Protect spectral projection, nonmonotone acceptance and stationarity evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::spectral_projected_gradient::{
    SpectralProjectedGradientOptions, SpectralStep, spectral_projected_gradient,
    spectral_projected_gradient_with_constraints,
};
use designopt_point::{
    EvaluationOptions, FirstDerivativeStencil, Objective, ObjectiveGradient, OptimizationStatus,
    PointBounds,
};
use ndarray::{ArrayView1, array};
use serde_json::Value;

/// Match both secant fits, the accepted window, and the difference between rejection and denial.
#[test]
fn spectral_search_matches_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G082-spectral-projected-gradient.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![-20.0, -20.0], array![20.0, 20.0])?;
    for case in vectors["cases"].as_array().unwrap() {
        let options = SpectralProjectedGradientOptions {
            spectral_step: SpectralStep::from_name(case["spectral_step"].as_str().unwrap())
                .unwrap(),
            memory: case["memory"].as_u64().unwrap() as usize,
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: Some(case["max_evaluations"].as_u64().unwrap() as usize),
            max_line_search_iterations: case["max_line_search_iterations"].as_u64().unwrap()
                as usize,
            ..Default::default()
        };
        if case["error"] == "ValueError" {
            assert!(
                matches!(options.validate(), Err(DesignOptError::InvalidInput(message)) if message.contains("memory"))
            );
            continue;
        }
        let result = spectral_projected_gradient(
            &mut |x: ArrayView1<'_, f64>| Ok(0.5 * x[0].powi(2) + 3.0 * x[1].powi(2)),
            array![10., 1.].view(),
            &bounds,
            &options,
            Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0], 6.0 * x[1]])),
            None,
        )?;
        let check = |actual: f64, expected: &Value| {
            let expected = expected.as_f64().unwrap();
            assert!(
                (actual - expected).abs() <= 1e-14 * expected.abs(),
                "{actual} != {expected}"
            );
        };
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        check(result.objective_value.unwrap(), &case["objective_value"]);
        for i in 0..2 {
            check(result.point[i], &case["point"][i]);
        }
        let norm = &case["projected_gradient_norm"];
        if norm["state"] == "unavailable" {
            assert_eq!(result.projected_gradient_norm, None);
        } else {
            check(result.projected_gradient_norm.unwrap(), norm);
        }
        let expected = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), expected.len());
        for (record, step) in result.history.iter().zip(expected) {
            check(record.spectral_step, &step["spectral_step"]);
            check(record.reference_value, &step["reference_value"]);
            check(record.objective_value, &step["objective_value"]);
            assert_eq!(step["step_size"], record.step_size);
            let search = record.line_search.as_ref().unwrap();
            assert_eq!(step["n_evaluations"], search.n_evaluations);
            assert_eq!(search.history.len(), search.n_evaluations + 1);
            assert_eq!(search.accepted_trial.is_some(), record.step_size > 0.0);
            assert_eq!(
                search.last_rejected_trial.is_some(),
                record.step_size == 0.0
            );
        }
    }
    Ok(())
}

/// A narrow box must not certify stationarity before the final step reaches the active bound.
#[test]
fn narrow_box_requires_a_fresh_gradient() -> Result<()> {
    let bounds = PointBounds::new(array![0., 0.], array![1e-12, 1.])?;
    let mut rows = 0;
    let result = spectral_projected_gradient(
        &mut |x: ArrayView1<'_, f64>| {
            rows += 1;
            assert!(bounds.contains(x));
            Ok(0.5 * ((x[0] - 1.).powi(2) + (x[1] - 0.5).powi(2)))
        },
        array![0., 0.5].view(),
        &bounds,
        &SpectralProjectedGradientOptions {
            max_iterations: 1,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1., x[1] - 0.5])),
        None,
    )?;
    assert_eq!(result.point, array![1e-12, 0.5]);
    assert!(result.success);
    assert_eq!(result.projected_gradient_norm, Some(0.0));
    assert_eq!(result.counts.objective, rows);
    assert_eq!((rows, result.counts.gradient), (2, 2));
    Ok(())
}

/// A denied final sweep leaves the new point without a stationarity claim.
#[test]
fn budget_denial_clears_the_old_norm() -> Result<()> {
    let result = spectral_projected_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(0.5 * x[0].powi(2)),
        array![1.].view(),
        &PointBounds::new(array![-2.], array![2.])?,
        &SpectralProjectedGradientOptions {
            max_evaluations: Some(4),
            evaluation_batch_size: None,
            retain_derivative_records: true,
            ..Default::default()
        },
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && result.point[0].abs() < 1e-9);
    assert_eq!(result.projected_gradient_norm, None);
    assert_eq!((result.counts.objective, result.counts.gradient), (4, 1));
    assert_eq!(
        result.history[0]
            .gradient_record
            .as_ref()
            .unwrap()
            .evaluations,
        2
    );
    Ok(())
}

/// A callback that hits its scalar budget still counts once.
#[test]
fn gradient_callback_counts_on_entry() -> Result<()> {
    let mut gradient =
        ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            scalar.evaluate(x)?;
            Ok(array![1.])
        });
    let result = spectral_projected_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![1.].view(),
        &PointBounds::unbounded(1)?,
        &SpectralProjectedGradientOptions {
            max_evaluations: Some(1),
            ..Default::default()
        },
        Some(&mut gradient),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!((result.counts.objective, result.counts.gradient), (1, 1));
    assert_eq!(result.projected_gradient_norm, None);
    Ok(())
}

/// The stop callback sees a rejected search and takes priority over its failure status.
#[test]
fn callback_can_stop_a_rejected_search() -> Result<()> {
    let result = spectral_projected_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(2.0 * x[0].powi(2)),
        array![1.].view(),
        &PointBounds::unbounded(1)?,
        &SpectralProjectedGradientOptions {
            max_line_search_iterations: 1,
            retain_evaluations: false,
            retain_line_search: false,
            retain_derivatives: false,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![4.0 * x[0]])),
        Some(&mut |record| {
            assert_eq!(record.step_size, 0.0);
            assert!(record.evaluation.is_none() && record.line_search.is_none());
            assert!(record.gradient.is_none() && record.search_direction.is_none());
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 1);
    Ok(())
}

/// Zero curvature uses the largest step. The final constraint witness must survive history thinning.
#[test]
fn linear_merit_keeps_accepted_constraint_evidence() -> Result<()> {
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 3.], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let result = spectral_projected_gradient_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.].view(),
        &PointBounds::new(array![0.], array![4.])?,
        &mut constraints,
        &SpectralProjectedGradientOptions {
            max_spectral_step: 3.,
            max_evaluations: Some(6),
            history_limit: Some(1),
            ..Default::default()
        },
        &EvaluationOptions::default(),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![-1.])),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert_eq!(result.constraint_violation, Some(1.));
    assert!(!result.success);
    assert_eq!((result.counts.objective, result.counts.constraints), (3, 3));
    assert_eq!(result.history.len(), 1);
    let last = &result.history[0];
    assert_eq!(last.iteration, 2);
    assert_eq!(last.spectral_step, 3.);
    assert_eq!(last.reference_value, 0.);
    let evaluation = last.evaluation.as_ref().unwrap();
    assert_eq!(evaluation.objective, -4.);
    assert_eq!(
        evaluation.constraints.as_ref().unwrap().inequality,
        array![1.]
    );
    let search = last.line_search.as_ref().unwrap();
    assert_eq!(
        search.accepted_evaluation.as_ref().unwrap().point,
        result.point
    );
    Ok(())
}

/// A disabled penalty runs for retained designs, never for gradient probes.
#[test]
fn finite_differences_skip_disabled_penalties() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let evaluation = EvaluationOptions {
        inequality_penalty: Some(PenaltyFunction::new(|r| {
            assert_eq!(r[0], 0.0);
            Ok(array![0.0])
        })),
        ..Default::default()
    };
    let result = spectral_projected_gradient_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &SpectralProjectedGradientOptions {
            max_evaluations: Some(6),
            ..Default::default()
        },
        &evaluation,
        None,
        None,
    )?;
    assert!(result.success);
    assert_eq!((result.counts.objective, result.counts.constraints), (3, 3));
    Ok(())
}

/// Reject incompatible stencils and invalid or unordered limits before objective calls.
#[test]
fn controls_reject_invalid_combinations() {
    for options in [
        SpectralProjectedGradientOptions {
            initial_spectral_step: 1e-20,
            ..Default::default()
        },
        SpectralProjectedGradientOptions {
            max_spectral_step: f64::INFINITY,
            ..Default::default()
        },
        SpectralProjectedGradientOptions {
            step_contraction_factor: 1.,
            ..Default::default()
        },
        SpectralProjectedGradientOptions {
            max_evaluations: Some(0),
            ..Default::default()
        },
        SpectralProjectedGradientOptions {
            first_derivative_stencil: FirstDerivativeStencil::Forward,
            gradient_relative_points: Some(array![0., 1.]),
            ..Default::default()
        },
    ] {
        assert!(matches!(
            options.validate(),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}
