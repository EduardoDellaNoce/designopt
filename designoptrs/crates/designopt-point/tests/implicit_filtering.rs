//! Check scale changes, projected steps and the evidence retained by implicit filtering.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, NonlinearConstraints, PenaltyFunction, RowBatchConstraints,
};
use designopt_point::implicit_filtering::{ImplicitFilteringOptions, implicit_filtering};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::{EvaluationOptions, OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{ArrayView1, ArrayView2, array};
use serde_json::Value;

/// Compare values on a unit interval allowing rounding in the inverse Hessian update.
fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() <= 1e-15,
        "{actual} differs from {expected}"
    );
}

/// Match backtracking, inverse curvature, a scale change and an interrupted line search.
#[test]
fn stencil_decisions_match_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G091-implicit-filtering.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    for case in vectors["cases"].as_array().unwrap() {
        let options = ImplicitFilteringOptions {
            initial_scale: case["initial_scale"].as_f64().unwrap(),
            minimum_scale: case["minimum_scale"].as_f64().unwrap(),
            max_evaluations: case["max_evaluations"].as_u64().unwrap() as usize,
            retain_stencil: true,
            ..Default::default()
        };
        if let Some(expected) = case["error"].as_str() {
            let Err(DesignOptError::InvalidInput(message)) = options.validate() else {
                panic!("an unreachable minimum scale must fail validation")
            };
            assert_eq!(message, expected);
            continue;
        }
        let mut quadratic = RowBatchObjective::new(|rows: ArrayView2<'_, f64>| {
            Ok(rows.column(0).mapv(|x| 1.5 * (x - 0.375).powi(2)))
        });
        let result = implicit_filtering(
            &mut quadratic,
            array![0.625].view(),
            &bounds,
            None,
            &options,
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        close(result.point[0], &case["point"][0]);
        close(result.objective_value.unwrap(), &case["objective_value"]);
        let counts = &case["counts"];
        assert_eq!(counts["objective"], result.counts.objective);
        assert_eq!(counts["objective_batches"], result.counts.objective_batches);
        assert_eq!(counts["gradient"], result.counts.gradient);
        assert_eq!(counts["hessian"], result.counts.hessian);
        assert_eq!(counts["subproblems"], result.counts.subproblems);
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (record, expected) in result.history.iter().zip(history) {
            assert_eq!(expected["iteration"], record.iteration);
            assert_eq!(expected["stencil_failure"], record.stencil_failure);
            assert_eq!(expected["update_applied"], record.update_applied);
            assert_eq!(
                expected["line_search_evaluations"],
                record.line_search_evaluations
            );
            close(record.point[0], &expected["point"][0]);
            close(record.gradient[0], &expected["gradient"][0]);
            close(record.scale, &expected["scale"]);
            close(record.step_size, &expected["step_size"]);
            let points = record.stencil_points.as_ref().unwrap();
            let values = record.stencil_objectives.as_ref().unwrap();
            assert_eq!(points.dim(), (2, 1));
            for i in 0..2 {
                close(points[(i, 0)], &expected["stencil_points"][i][0]);
                close(values[i], &expected["stencil_objectives"][i]);
            }
        }
    }
    Ok(())
}

/// A denied residual batch preserves the stencil observation and the trial objective charge.
#[test]
fn denied_trial_keeps_accepted_witness() -> Result<()> {
    let mut batches = Vec::new();
    let mut callback = RowBatchConstraints::new(|points: ArrayView2<'_, f64>| {
        batches.push(points.nrows());
        points
            .rows()
            .into_iter()
            .map(|x| ConstraintResiduals::new(array![x[0] - batches.len() as f64], array![]))
            .collect()
    });
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut callback, None, None)?;
    let options = ImplicitFilteringOptions {
        max_evaluations: 7,
        ..Default::default()
    };
    let result = implicit_filtering(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&x)),
        array![0.5].view(),
        &PointBounds::new(array![0.0], array![1.0])?,
        Some(&mut constraints),
        &options,
        Some(&mut |_| panic!("a budget interruption is not a completed iteration")),
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.n_iterations, 0);
    assert!(!result.success);
    assert_eq!(result.point, array![0.375]);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.final_constraints.unwrap().inequality, array![-1.625]);
    assert_eq!((result.counts.objective, result.counts.constraints), (4, 3));
    assert_eq!(result.counts.constraint_batches, 2);
    assert_eq!(batches, [1, 2]);
    Ok(())
}

/// History thinning preserves callback priority and a denied final stencil cannot certify convergence.
#[test]
fn final_stencil_needs_complete_evidence() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let mut options = ImplicitFilteringOptions {
        initial_scale: 0.5,
        minimum_scale: 0.1,
        history_limit: Some(1),
        max_evaluations: 9,
        ..Default::default()
    };
    let mut scales = Vec::new();
    let stopped = implicit_filtering(
        &mut sphere,
        array![0.0].view(),
        &bounds,
        None,
        &options,
        Some(&mut |record| {
            assert!(record.stencil_failure);
            scales.push(record.scale);
            record.scale == options.minimum_scale
        }),
    )?;
    assert_eq!(stopped.status, OptimizationStatus::Stopped);
    assert_eq!(scales, [0.5, 0.25, 0.125, 0.1]);
    assert_eq!(stopped.history.len(), 1);
    assert_eq!(stopped.history[0].counts, stopped.counts);
    options.max_evaluations = 8;
    let denied = implicit_filtering(
        &mut sphere,
        array![0.0].view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    assert_eq!(denied.status, OptimizationStatus::MaxEvaluations);
    assert_eq!((denied.counts.objective, denied.n_iterations), (7, 3));
    Ok(())
}

/// Only free coordinates contribute probes and the center supplies the missing endpoint at a bound.
#[test]
fn one_sided_probes_reach_the_sphere_minimum() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 0.0, 0.0], array![1.0, 0.0, 1.0])?;
    let mut calls = 0;
    let result = implicit_filtering(
        &mut |x: ArrayView1<'_, f64>| {
            assert!(bounds.contains(x));
            calls += 1;
            Ok(x.dot(&x))
        },
        array![1.0, 0.0, 0.6].view(),
        &bounds,
        None,
        &ImplicitFilteringOptions::default(),
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![0.0, 0.0, 0.0]);
    assert_eq!(result.counts.objective, calls);
    let gradient = &result.history[0].gradient;
    assert_eq!(gradient[0], 1.875);
    assert_eq!(gradient[1], 0.0);
    assert!((gradient[2] - 1.2).abs() < 1e-14);
    Ok(())
}

/// A lost probe on one free axis and an infinite barrier merit both invalidate the evidence.
#[test]
fn unavailable_stencil_is_not_convergence() -> Result<()> {
    let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let mut options = ImplicitFilteringOptions {
        minimum_scale: 0.125,
        ..Default::default()
    };
    let collapsed = implicit_filtering(
        &mut sphere,
        array![1e16, 0.0].view(),
        &PointBounds::new(array![1e16, -1.0], array![1e16 + 2.0, 1.0])?,
        None,
        &options,
        None,
    )?;
    assert_eq!(
        collapsed.status,
        OptimizationStatus::NoRepresentableProgress
    );
    let mut inequality =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.1], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut inequality, None, None)?;
    options.evaluation = EvaluationOptions {
        penalty_constant: 1.0,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let saturated = implicit_filtering(
        &mut sphere,
        array![0.0].view(),
        &PointBounds::new(array![-1.0], array![1.0])?,
        Some(&mut source),
        &options,
        None,
    )?;
    assert_eq!(saturated.status, OptimizationStatus::NumericalError);
    assert_eq!(saturated.counts.gradient, 1);
    assert!(!saturated.success);
    Ok(())
}
