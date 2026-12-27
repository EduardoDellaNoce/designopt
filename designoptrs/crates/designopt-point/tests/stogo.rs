//! Check StoGO box selection, local evidence and interrupted observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::branin;
use designopt_point::merit::Scalarizer;
use designopt_point::stogo::{StogoIteration, StogoOptions, stogo};
use designopt_point::workflow::{PointProblem, SolverDetails};
use designopt_point::{
    EvaluationBudget, EvaluationOptions, Objective, ObjectiveEvaluator, ObjectiveGradient,
    OptimizationStatus, PointBounds,
};
use ndarray::{ArrayView1, Axis, array};
use serde_json::{Value, json};

/// A linear merit makes the solution and split order independent of the random starts.
#[test]
fn stogo_matches_designoptpy() -> Result<()> {
    let vector: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G146-stogo.json")).unwrap();
    for case in vector["cases"].as_array().unwrap() {
        let mut f = |x: ArrayView1<'_, f64>| Ok(-x[0]);
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.0]);
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut problem = PointProblem::new(&mut f, bounds, array![0.25].view());
        let options = StogoOptions {
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            starts_per_box: 1,
            ..Default::default()
        };
        let result = stogo(&mut problem, &options, Some(&mut gradient), None)?;
        assert_eq!(json!(result.point.to_vec()), case["point"]);
        assert_eq!(json!(result.objective_value), case["objective_value"]);
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.solver_status, result.status);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.budget_exhausted, case["budget_exhausted"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.history.len(), result.n_iterations);
        for (i, visit) in result.history.iter().enumerate() {
            assert_eq!(json!(visit.parent_iteration), case["parent_iterations"][i]);
            assert_eq!(visit.sample[0], case["samples"][i]);
            assert_eq!(json!(visit.estimated_lower_bound), case["estimates"][i]);
        }
    }
    Ok(())
}

/// Branin's published minimum tests local convergence without a global certificate.
#[test]
fn branin_keeps_the_local_evidence_and_counts_all_probes() -> Result<()> {
    let mut rows = 0;
    let bounds = PointBounds::new(array![-5.0, 0.0], array![10.0, 15.0])?;
    let mut f = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        rows += 1;
        Ok(branin(x.insert_axis(Axis(0)))?[0])
    };
    let mut problem = PointProblem::new(&mut f, bounds.clone(), array![0.0, 0.0].view());
    let options = StogoOptions {
        max_iterations: 5,
        starts_per_box: 1,
        seed: 42,
        ..Default::default()
    };
    let result = stogo(&mut problem, &options, None, None)?;
    assert!((result.objective_value.unwrap() - 5.0 / (4.0 * std::f64::consts::PI)).abs() < 1e-10);
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, rows);
    assert_eq!(result.counts.objective_batches, rows);
    assert_eq!(result.counts.subproblems, 5);
    assert_eq!(result.local_runs.len(), 5);
    assert!(result.local_runs.iter().any(|r| r.result.success));
    let mut gradients = 5;
    for (visit, run) in result.history.iter().zip(&result.local_runs) {
        assert!(visit.bounds.contains(run.start.view()));
        assert!(visit.bounds.contains(run.result.point.view()));
        let SolverDetails::LimitedMemoryBfgs(local) = &run.result.details else {
            panic!("missing local evidence");
        };
        gradients += local.counts.gradient;
        let mut estimate = visit.sample_value;
        for (j, &x) in visit.sample.iter().enumerate() {
            let limit = local
                .history
                .iter()
                .map(|step| step.gradient[j].abs())
                .fold(visit.sample_gradient[j].abs(), f64::max);
            assert_eq!(visit.gradient_limits[j], limit);
            estimate -= limit * (x - visit.bounds.lower()[j]).max(visit.bounds.upper()[j] - x);
        }
        assert!((visit.estimated_lower_bound.unwrap() - estimate).abs() < 1e-10);
    }
    assert_eq!(result.counts.gradient, gradients);
    assert_eq!(result.history[3].split_dimension, Some(1));
    Ok(())
}

/// One scalarization and a fixed coordinate apply to samples, local starts and replay alike.
#[test]
fn progress_receives_every_box_even_with_thinned_history() -> Result<()> {
    let mut vector = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[1]]);
    let policy = EvaluationOptions {
        scalarizer: Some(Scalarizer::new(|rows| {
            Ok(2.0 * &rows.column(1) - rows.column(0))
        })),
        ..Default::default()
    };
    let mut evaluator = ObjectiveEvaluator::with_vector_objective(&mut vector, None, policy)?;
    let mut scalar = |x: ArrayView1<'_, f64>| evaluator.scalar(x);
    let mut calls = 0;
    let mut gradient = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert_eq!(x[1], 3.0);
        Ok(array![-1.0, 2.0])
    };
    let bounds = PointBounds::new(array![0.0, 3.0], array![1.0, 3.0])?;
    let mut problem = PointProblem::new(&mut scalar, bounds, array![0.2, 3.0].view());
    let mut observed = Vec::new();
    let mut stop = |visit: &StogoIteration| {
        observed.push(visit.clone());
        visit.iteration == 4
    };
    let options = StogoOptions {
        seed: 7,
        history_stride: 2,
        history_limit: Some(2),
        ..Default::default()
    };
    let result = stogo(&mut problem, &options, Some(&mut gradient), Some(&mut stop))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(
        result.counts.analytic_gradient,
        Some(result.counts.gradient)
    );
    assert_eq!(result.local_runs.len(), 8);
    assert_eq!(
        result
            .history
            .iter()
            .map(|v| v.iteration)
            .collect::<Vec<_>>(),
        [2, 4]
    );
    assert_eq!(observed[1].estimated_lower_bound, Some(5.5));
    assert_eq!(observed[2].estimated_lower_bound, Some(5.0));
    assert_eq!(observed[3].parent_iteration, Some(3));
    assert_eq!(observed[3].local_run_indices, [6, 7]);
    assert_eq!(observed[3].sample, array![0.625, 3.0]);
    let replay = stogo(
        &mut problem,
        &StogoOptions {
            max_iterations: 4,
            retain_history: false,
            ..options
        },
        Some(&mut gradient),
        None,
    )?;
    assert!(replay.history.is_empty());
    assert_eq!(calls, result.counts.gradient + replay.counts.gradient);
    assert_eq!(
        evaluator.counts().objective,
        result.counts.objective + replay.counts.objective
    );
    for (run, repeated) in result.local_runs.iter().zip(&replay.local_runs) {
        assert_eq!(run.start, repeated.start);
    }
    Ok(())
}

/// Interrupted gradients keep every earlier improvement and never request an extra witness row.
#[test]
fn row_limits_preserve_partial_local_runs_and_take_precedence_over_stops() -> Result<()> {
    for cap in [0, 1, 2, 3, 5, 7] {
        let mut rows = Vec::new();
        let mut f = |x: ArrayView1<'_, f64>| {
            rows.push(x[0]);
            Ok(x[0].powi(2))
        };
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut problem = PointProblem::new(&mut f, bounds, array![0.9].view());
        problem.evaluation_budget = EvaluationBudget { total: Some(cap) };
        let options = StogoOptions {
            max_iterations: usize::from(cap > 1),
            max_evaluations: 8,
            seed: 3,
            ..Default::default()
        };
        let mut records = 0;
        let mut stop = |_: &StogoIteration| {
            records += 1;
            true
        };
        let result = stogo(&mut problem, &options, None, Some(&mut stop))?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.counts.objective, cap);
        assert_eq!(rows.len(), cap);
        assert_eq!(records, usize::from(cap >= 3));
        assert_eq!(result.initial_rng_state.is_some(), cap > 3);
        let best = rows.into_iter().reduce(f64::min);
        assert_eq!(result.objective_value, best.map(|x| x * x));
        assert_eq!(result.feasible, best.map(|_| true));
        if let Some(point) = best {
            assert_eq!(result.point[0], point);
        }
        if cap > 3 {
            let run = &result.local_runs[0];
            assert_eq!(run.result.status, OptimizationStatus::MaxEvaluations);
            assert_eq!(run.counts.objective, cap - 3);
            assert_eq!(result.counts.subproblems, 1);
            assert_eq!(result.history[0].local_run_indices, [0]);
            assert_eq!(
                result.history[0].objective_value,
                result.objective_value.unwrap()
            );
        }
    }
    Ok(())
}

/// An analytic callback may discover a better row before a second probe exceeds the cap.
#[test]
fn analytic_probe_counts_survive_a_denied_gradient() -> Result<()> {
    let mut f = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut f, bounds, array![0.75].view());
    let mut gradient =
        ObjectiveGradient::new(|scalar: &mut dyn Objective, _: ArrayView1<'_, f64>| {
            scalar.evaluate(array![0.25].view())?;
            scalar.evaluate(array![0.0].view())?;
            Ok(array![1.0])
        });
    let options = StogoOptions {
        max_evaluations: 2,
        ..Default::default()
    };
    let result = stogo(&mut problem, &options, Some(&mut gradient), None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.counts.analytic_gradient, Some(1));
    assert_eq!(result.objective_value, Some(0.25));
    assert!(result.history.is_empty());
    Ok(())
}

/// Bisection must leave enough space for accurate bounded finite differences.
#[test]
fn narrow_children_stop_before_the_stencil_collapses() -> Result<()> {
    let mut f = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let bounds = PointBounds::new(array![1.0], array![1.000000002])?;
    let mut problem = PointProblem::new(&mut f, bounds, array![1.0].view());
    let result = stogo(&mut problem, &StogoOptions::default(), None, None)?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert!(result.n_iterations > 0 && !result.success);
    assert_eq!(result.objective_value, Some(1.0));
    Ok(())
}

/// Invalid controls and unsupported domains must fail before sampling.
#[test]
fn validation_precedes_the_initial_observation() -> Result<()> {
    let mut f = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected evaluation") };
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut f, bounds, array![0.5].view());
    let options = StogoOptions {
        starts_per_box: 0,
        ..Default::default()
    };
    assert!(
        stogo(&mut problem, &options, None, None)
            .unwrap_err()
            .to_string()
            .contains("starts_per_box")
    );
    let defaults = StogoOptions::default();
    problem.integer_variables.push(0);
    assert!(stogo(&mut problem, &defaults, None, None).is_err());
    problem.integer_variables.clear();
    problem.bounds = PointBounds::unbounded(1)?;
    assert!(stogo(&mut problem, &defaults, None, None).is_err());
    Ok(())
}
