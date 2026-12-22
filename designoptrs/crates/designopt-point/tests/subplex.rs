//! Protect Subplex regrouping, row accounting and geometric convergence evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::subplex::{SubplexIteration, SubplexOptions, subplex};
use designopt_point::{EvaluationOptions, OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{Array1, ArrayView1, Axis, array};
use serde_json::{Value, json};

/// Reproduce the reference partition, rescaling and partial initialization exactly.
#[test]
fn adaptive_cycles_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G090-subplex.json")).unwrap();
    for case in data["cases"].as_array().unwrap() {
        let options = &case["options"];
        if let Some(error) = case["error"].as_str() {
            let controls = SubplexOptions {
                simplex_reduction: options["simplex_reduction"].as_f64().unwrap(),
                ..Default::default()
            };
            assert!(
                matches!(controls.validate(), Err(DesignOptError::InvalidInput(message)) if message == error)
            );
            continue;
        }
        let controls = SubplexOptions {
            initial_step: options["initial_step"].as_f64().unwrap(),
            max_iterations: options["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: options["max_evaluations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let row = |name: &str| {
            Array1::from(serde_json::from_value::<Vec<f64>>(case[name].clone()).unwrap())
        };
        let target = row("target");
        let bounds = PointBounds::new(row("lower"), row("upper"))?;
        let mut sphere = RowBatchObjective::new(|points| {
            assert!(points.rows().into_iter().all(|x| bounds.contains(x)));
            Ok(points.map_axis(Axis(1), |x| (&x - &target).mapv(|v| v * v).sum()))
        });
        let result = subplex(
            &mut sphere,
            row("initial_design").view(),
            &bounds,
            None,
            &controls,
            None,
        )?;
        assert_eq!(json!(result.point.to_vec()), case["point"]);
        assert_eq!(json!(result.objective_value), case["objective_value"]);
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(
            result.counts.objective_batches,
            case["counts"]["objective_batches"]
        );
        assert_eq!(result.counts.subproblems, case["counts"]["subproblems"]);
        let history: Vec<_> = result
            .history
            .iter()
            .map(|r| {
                json!({
                    "subspaces": r.subspaces, "steps": r.steps.to_vec(),
                    "displacement": r.displacement.to_vec(), "step_norm": r.step_norm
                })
            })
            .collect();
        assert_eq!(json!(history), case["history"]);
    }
    Ok(())
}

/// A zero step reduction would leave the next scale without a finite upper limit.
#[test]
fn step_reduction_must_be_positive() {
    let controls = SubplexOptions {
        step_reduction: 0.0,
        ..Default::default()
    };
    assert!(
        controls
            .validate()
            .unwrap_err()
            .to_string()
            .contains("step_reduction")
    );
}

/// Repeated two-coordinate searches reach the Moré-Garbow-Hillstrom Rosenbrock minimum.
#[test]
fn rosenbrock_minimum() -> Result<()> {
    let reference = more_garbow_hillstrom(1)?;
    let mut objective = |x: ArrayView1<'_, f64>| reference.problem.objective(x);
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let options = SubplexOptions::default();
    let result = subplex(
        &mut objective,
        reference.problem.initial_design.view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    assert!(result.success);
    assert!(
        (&result.point - &reference.design)
            .iter()
            .all(|x| x.abs() < 1e-5)
    );
    assert!((result.objective_value.unwrap() - reference.value).abs() < 1e-10);
    assert!(result.history.last().unwrap().step_norm <= options.step_tolerance);
    Ok(())
}

/// A denied expansion keeps the improving reflection without another constraint query.
#[test]
fn interrupted_search_keeps_the_accepted_observation() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut observations = Vec::new();
    let mut residuals = |x: ArrayView1<'_, f64>| {
        observations.push(x[0]);
        ConstraintResiduals::new(array![x[0] - 1.0], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    for cap in [1, 7] {
        let options = SubplexOptions {
            max_evaluations: cap,
            initial_step: 0.125,
            ..Default::default()
        };
        let result = subplex(
            &mut objective,
            array![0.0].view(),
            &bounds,
            Some(&mut constraints),
            &options,
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.n_iterations, 0);
        if cap == 1 {
            assert_eq!(result.objective_value, None);
            assert_eq!(result.feasible, None);
            assert_eq!(result.counts.total(), 0);
        } else {
            assert_eq!(result.counts.subproblems, 1);
            assert_eq!(result.counts.objective, 3);
            assert_eq!(result.counts.constraints, 3);
            assert_eq!(result.objective_value, Some(-0.25));
            assert_eq!(result.final_constraints.unwrap().inequality, array![-0.75]);
        }
    }
    assert_eq!(observations, [0.0, 0.125, 0.25]);
    Ok(())
}

/// The callback sees every completed cycle and stops before geometric convergence.
#[test]
fn progress_precedes_convergence_and_survives_history_thinning() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let options = SubplexOptions {
        initial_step: 0.125,
        step_tolerance: 0.02,
        history_limit: Some(1),
        retain_evaluations: true,
        ..Default::default()
    };
    let mut cycles = Vec::new();
    let mut stop = |cycle: &SubplexIteration| {
        cycles.push(cycle.iteration);
        cycle.iteration == 2
    };
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let result = subplex(
        &mut objective,
        array![0.0].view(),
        &bounds,
        None,
        &options,
        Some(&mut stop),
    )?;
    assert_eq!(cycles, [1, 2]);
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success);
    assert_eq!(result.history.len(), 1);
    let last = &result.history[0];
    assert!(last.step_norm <= options.step_tolerance);
    assert_eq!(last.counts, result.counts);
    assert_eq!(last.evaluation.as_ref().unwrap().point, result.point);
    Ok(())
}

/// Feasible observations with an infinite barrier cannot certify a minimum.
#[test]
fn infinite_barrier_prevents_geometric_success() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let options = SubplexOptions {
        evaluation: EvaluationOptions {
            penalty_constant: 1.0,
            inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = subplex(
        &mut objective,
        array![0.0].view(),
        &bounds,
        Some(&mut constraints),
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFiniteCandidate);
    assert_eq!(result.feasible, Some(true));
    assert!(!result.success);
    Ok(())
}

/// A lost simplex edge cannot certify convergence on a narrow physical interval.
#[test]
fn unrepresentable_offsets_stop_before_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![1.0], array![1.0_f64.next_up()])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let result = subplex(
        &mut objective,
        array![1.0].view(),
        &bounds,
        None,
        &SubplexOptions::default(),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert!(!result.success);
    Ok(())
}
