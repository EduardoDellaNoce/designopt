//! Check bounded Powell cycles and Brent line evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints, PenaltyFunction};
use designopt_point::gradient_methods::steepest_descent_with_line_search;
use designopt_point::line_search::{BrentOptions, brent_search, brent_search_with_evaluator};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::powell_conjugate_directions::{
    PowellConjugateDirectionsOptions, powell_conjugate_directions,
};
use designopt_point::{EvaluationOptions, ObjectiveEvaluator, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() <= 1e-14,
        "{actual} differs from {expected}"
    );
}

/// Check replacements, budget interruptions and the order of the signed line probes.
#[test]
fn powell_and_brent_match_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G088-powell-conjugate-directions.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![-3., -3.], array![3., 3.])?;
    for case in vectors["cases"].as_array().unwrap() {
        if let Some(minimum) = case["minimum_step"].as_f64() {
            let line = brent_search(
                &mut |x: ArrayView1<'_, f64>| Ok((x[0] + 0.125).powi(2)),
                array![0.].view(),
                array![1.].view(),
                case["maximum_step"].as_f64().unwrap(),
                minimum,
                None,
                &BrentOptions::default(),
                None,
            );
            if let Some(expected) = case["error"].as_str() {
                assert!(
                    matches!(line, Err(DesignOptError::InvalidInput(message)) if message == expected)
                );
                continue;
            }
            let line = line?;
            assert_eq!(case["converged"], line.converged);
            assert_eq!(case["interval_converged"], line.interval_converged);
            assert_eq!(case["n_evaluations"], line.n_evaluations);
            close(line.step_size, &case["step_size"]);
            close(line.final_interval.0, &case["final_interval"][0]);
            close(line.final_interval.1, &case["final_interval"][1]);
            assert_eq!(
                case["iterations"],
                serde_json::json!(
                    line.iterations
                        .iter()
                        .map(|t| t.phase.as_str())
                        .collect::<Vec<_>>()
                )
            );
            continue;
        }
        let o = &case["options"];
        let options = PowellConjugateDirectionsOptions {
            max_iterations: o["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: o["max_evaluations"].as_u64().unwrap() as usize,
            line_search: BrentOptions {
                max_iterations: o["line_search"]["max_iterations"].as_u64().unwrap() as usize,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut rows = 0;
        let result = powell_conjugate_directions(
            &mut |x: ArrayView1<'_, f64>| {
                rows += 1;
                Ok((x[0] - x[1]).powi(2) + (x[1] - 1.).powi(2))
            },
            array![0., 0.].view(),
            &bounds,
            None,
            &options,
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["solver_status"], result.solver_status.as_str());
        assert_eq!(case["feasible"], result.feasible.unwrap());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        assert_eq!(rows, result.counts.objective);
        close(result.point[0], &case["point"][0]);
        close(result.point[1], &case["point"][1]);
        close(result.objective_value.unwrap(), &case["objective_value"]);
        let history = case["history"].as_array().unwrap();
        assert_eq!(history.len(), result.history.len());
        for (cycle, expected) in result.history.iter().zip(history) {
            assert_eq!(
                cycle.replaced_direction,
                expected["replaced_direction"].as_u64().map(|n| n as usize)
            );
            let lines = expected["line_searches"].as_array().unwrap();
            assert_eq!(cycle.line_searches.len(), lines.len());
            for (line, reference) in cycle.line_searches.iter().zip(lines) {
                assert_eq!(reference["converged"], line.converged);
                assert_eq!(reference["interval_converged"], line.interval_converged);
                assert_eq!(reference["n_evaluations"], line.n_evaluations);
            }
        }
    }
    Ok(())
}

/// An endpoint minimum must retain its observation even without trial history.
#[test]
fn both_step_limits_clip_to_the_box() -> Result<()> {
    let bounds = PointBounds::new(array![1.], array![4.])?;
    let mut points = Vec::new();
    let mut linear = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        points.push(x[0]);
        Ok(x[0])
    };
    let mut evaluator = ObjectiveEvaluator::new(&mut linear, None, Default::default())?;
    let line = brent_search_with_evaluator(
        &mut evaluator,
        array![2.].view(),
        array![2.].view(),
        f64::INFINITY,
        f64::NEG_INFINITY,
        Some(&bounds),
        &BrentOptions {
            retain_history: false,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(line.n_evaluations, points.len());
    assert!(points.contains(&1.) && points.contains(&4.));
    assert!(line.interval_converged && line.converged && line.iterations.is_empty());
    assert_eq!(line.step_size, -0.5);
    assert_eq!(line.accepted_trial.unwrap().point, array![1.]);
    assert_eq!(line.accepted_evaluation.unwrap().objective, 1.);
    Ok(())
}

/// A gradient solver must be able to request a forward-only Brent search.
#[test]
fn gradient_callback_uses_brent() -> Result<()> {
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let result = steepest_descent_with_line_search(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.].view(),
        &bounds,
        &Default::default(),
        Default::default(),
        &mut BrentOptions::default(),
    )?;
    assert!(result.point[0].abs() <= 1e-8);
    Ok(())
}

/// Fixed coordinates must stay outside the free basis on Hock and Schittkowski problem 1.
#[test]
fn bounded_hs1_reaches_reference_minimum() -> Result<()> {
    let reference = hock_schittkowski(1)?;
    let start = &reference.problem.initial_design;
    let bounds = PointBounds::new(array![-3., -1.5, 5.], array![3., 3., 5.])?;
    let mut cycles = 0;
    let options = PowellConjugateDirectionsOptions {
        history_stride: 3,
        history_limit: Some(2),
        ..Default::default()
    };
    let result = powell_conjugate_directions(
        &mut |x: ArrayView1<'_, f64>| {
            assert!(bounds.contains(x));
            reference.problem.objective(array![x[0], x[1]].view())
        },
        array![start[0], start[1], 5.].view(),
        &bounds,
        None,
        &options,
        Some(&mut |cycle| {
            cycles += 1;
            assert_eq!(cycle.directions.dim(), (2, 3));
            assert!(cycle.directions.column(2).iter().all(|&d| d == 0.));
            false
        }),
    )?;
    assert!(result.success);
    assert_eq!(cycles, result.n_iterations);
    assert_eq!(result.history.len(), 2);
    assert_eq!(result.history.last().unwrap().iteration, cycles);
    for i in 0..2 {
        assert!((result.point[i] - reference.design[i]).abs() <= 1e-6);
    }
    assert!((result.objective_value.unwrap() - reference.value).abs() <= 1e-10);
    Ok(())
}

/// A lower extrapolated merit alone cannot justify a replacement.
#[test]
fn replacement_requires_powells_quadratic_test() -> Result<()> {
    let bounds = PointBounds::new(array![-3., -3.], array![3., 3.])?;
    let result = powell_conjugate_directions(
        &mut |x: ArrayView1<'_, f64>| {
            Ok(x[0].powi(2) + x[1].powi(2) - 0.5 * x[0] * x[1] - (2. * x[0] + 1.5 * x[1]))
        },
        array![0., 0.].view(),
        &bounds,
        None,
        &PowellConjugateDirectionsOptions {
            max_iterations: 1,
            ..Default::default()
        },
        None,
    )?;
    let cycle = &result.history[0];
    assert!((cycle.extrapolated_objective.unwrap() + 1.).abs() < 1e-6);
    assert!(cycle.replaced_direction.is_none());
    Ok(())
}

/// The stop callback precedes convergence and qualification reuses the accepted residuals.
#[test]
fn stopped_cycle_keeps_accepted_constraints() -> Result<()> {
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut rows = 0;
    let mut constraint = |_: ArrayView1<'_, f64>| {
        rows += 1;
        ConstraintResiduals::new(array![-(rows as f64)], array![])
    };
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut constraint, None, None)?;
    let result = powell_conjugate_directions(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![0.].view(),
        &bounds,
        Some(&mut source),
        &Default::default(),
        Some(&mut |_| true),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success);
    assert_eq!(result.final_constraints.unwrap().inequality, array![-1.]);
    assert!(rows > 1);
    assert_eq!(rows, result.counts.constraints);
    assert_eq!(rows, result.counts.objective);
    Ok(())
}

/// A denied first constraint and an infinite barrier provide different evidence.
#[test]
fn missing_and_infinite_merits_cannot_certify_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut constraint =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + 2.], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut constraint, None, None)?;
    for cap in [1, 1000] {
        let options = PowellConjugateDirectionsOptions {
            max_evaluations: cap,
            evaluation: EvaluationOptions {
                penalty_constant: 1.,
                inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
                ..Default::default()
            },
            ..Default::default()
        };
        let result = powell_conjugate_directions(
            &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
            array![0.].view(),
            &bounds,
            Some(&mut source),
            &options,
            None,
        )?;
        assert!(!result.success);
        if cap == 1 {
            assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
            assert_eq!((result.counts.objective, result.counts.constraints), (1, 0));
            assert_eq!((result.objective_value, result.feasible), (None, None));
        } else {
            assert_eq!(result.status, OptimizationStatus::NoFiniteCandidate);
            assert_eq!(result.objective_value, Some(f64::INFINITY));
        }
    }
    Ok(())
}

/// Infinite tolerances or box widths would invalidate the stopping test or initial basis.
#[test]
fn controls_and_widths_are_checked_before_work() -> Result<()> {
    let options = PowellConjugateDirectionsOptions {
        objective_tolerance: f64::INFINITY,
        ..Default::default()
    };
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("objective_tolerance")
    );
    let line = BrentOptions {
        step_tolerance: f64::INFINITY,
        ..Default::default()
    };
    assert!(
        line.validate()
            .unwrap_err()
            .to_string()
            .contains("step_tolerance")
    );
    let bounds = PointBounds::new(array![-f64::MAX], array![f64::MAX])?;
    assert!(
        powell_conjugate_directions(
            &mut |_: ArrayView1<'_, f64>| unreachable!(),
            array![0.].view(),
            &bounds,
            None,
            &Default::default(),
            None
        )
        .is_err()
    );
    Ok(())
}
